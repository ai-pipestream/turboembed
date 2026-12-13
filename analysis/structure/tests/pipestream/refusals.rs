//! Negative validation and wire-framing refusal tests for `turbo_structure::pipestream`.

use turbo_structure::pipestream::{PipestreamError, ingest};

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group, enc_group_parent, enc_prov_charspan,
    enc_prov_page, enc_prov_time, enc_ref, enc_source_track, enc_wrapped_text,
};

fn assert_invalid(bytes: &[u8], want_ref: &str, want_msg: &str) {
    let err = ingest(bytes).err().unwrap_or_else(|| panic!("expected refusal ({want_ref}: {want_msg}), got Ok"));
    match &err {
        PipestreamError::Invalid { self_ref, detail } => {
            assert!(self_ref.contains(want_ref), "expected ref {want_ref:?}, got {self_ref:?} ({detail})");
            assert!(
                detail.to_ascii_lowercase().contains(&want_msg.to_ascii_lowercase()),
                "expected {want_msg:?} in {detail:?}"
            );
        }
        other => panic!("expected PipestreamError::Invalid, got {other:?}"),
    }
}

#[test]
fn refuses_corrupt_wire_frames_and_invalid_utf8() {
    // Truncated varint.
    assert!(matches!(ingest(&[0x08, 0x80]), Err(PipestreamError::Wire(_))));
    // Varint overflowing 64 bits (10th byte > 1).
    assert!(matches!(
        ingest(&[0x20, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02]),
        Err(PipestreamError::Wire(_))
    ));
    // Field number 0.
    assert!(matches!(ingest(&[0x00]), Err(PipestreamError::Wire(_))));
    // Truncated length-delimited payload on field 3 (name).
    assert!(matches!(ingest(&[0x1A, 0x08, b'a', b'b']), Err(PipestreamError::Wire(_))));
    // Invalid UTF-8 string in field 3 (name).
    assert!(matches!(ingest(&[0x1A, 0x02, 0xFF, 0xFE]), Err(PipestreamError::Wire(_))));
    // Unexpected end-group wire type (4) at top level.
    assert!(matches!(ingest(&[0x0C]), Err(PipestreamError::Wire(_))));
    // Unclosed group wire type (3).
    assert!(matches!(ingest(&[0xFB, 0x01]), Err(PipestreamError::Wire(_))));
    // Wrong wire type on string field 3 (varint instead of bytes).
    assert!(matches!(ingest(&[0x18, 0x01]), Err(PipestreamError::Wire(_))));
}

#[test]
fn refuses_group_cycles_and_duplicate_dag_references() {
    // Two-node cycle: #/groups/0 -> #/groups/1 -> #/groups/0.
    let mut doc = ProtoBuf::new();
    doc.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/groups/0"]));
    doc.raw_bytes(6, &enc_group("#/groups/0", 4, 1, &["#/groups/1"]));
    doc.raw_bytes(6, &enc_group("#/groups/1", 4, 1, &["#/groups/0"]));
    assert_invalid(&doc.into_bytes(), "#/groups/", "cycle");

    // Self-cycle on #/groups/0.
    let mut self_cycle = ProtoBuf::new();
    self_cycle.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/groups/0"]));
    self_cycle.raw_bytes(6, &enc_group("#/groups/0", 4, 1, &["#/groups/0"]));
    assert_invalid(&self_cycle.into_bytes(), "#/groups/0", "cycle");

    // Duplicate DAG reference: #/texts/0 referenced in both #/body and #/groups/0.
    let mut dag = ProtoBuf::new();
    dag.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/groups/0", "#/texts/0"]));
    dag.raw_bytes(6, &enc_group("#/groups/0", 4, 1, &["#/texts/0"]));
    dag.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "shared"), |_| {}));
    assert_invalid(&dag.into_bytes(), "#/groups/0", "duplicate dag");
}

#[test]
fn refuses_missing_and_malformed_json_pointer_refs() {
    // Out-of-range #/texts/5.
    let mut missing = ProtoBuf::new();
    missing.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/5"]));
    assert_invalid(&missing.into_bytes(), "#/body", "out of range");

    // Malformed pointer without #/ prefix.
    let mut malformed = ProtoBuf::new();
    malformed.raw_bytes(5, &enc_group("#/body", 0, 1, &["texts/0"]));
    assert_invalid(&malformed.into_bytes(), "#/body", "malformed $ref");

    // Unknown arena name.
    let mut unknown = ProtoBuf::new();
    unknown.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/widgets/0"]));
    assert_invalid(&unknown.into_bytes(), "#/body", "unknown $ref arena");

    // Broken caption $ref on TableItem.
    let mut bad_cap = ProtoBuf::new();
    bad_cap.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    bad_cap.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).raw_bytes(8, &enc_ref("#/texts/99"));
    });
    assert_invalid(&bad_cap.into_bytes(), "#/tables/0", "out of range");
}

#[test]
fn refuses_invalid_table_dimensions_and_out_of_bounds_or_overlapping_cells() {
    // Out-of-bounds cell (row 2 in a 2x2 table).
    let mut oob = ProtoBuf::new();
    oob.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    oob.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 2).int32(3, 2);
            d.raw_bytes(
                1,
                &enc_cell(&CellSpec {
                    r: 2,
                    c: 0,
                    r_span: 1,
                    c_span: 1,
                    text: "bad",
                    col_hdr: false,
                    row_hdr: false,
                    bbox: None,
                    ref_item: None,
                    align: 0,
                }),
            );
        });
    });
    assert_invalid(&oob.into_bytes(), "#/tables/0", "exceeds table bounds");

    // Overlapping spanned cells at (0, 1).
    let mut overlap = ProtoBuf::new();
    overlap.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    overlap.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 2);
            for (c, span) in [(0, 2), (1, 1)] {
                d.raw_bytes(
                    1,
                    &enc_cell(&CellSpec {
                        r: 0,
                        c,
                        r_span: 1,
                        c_span: span,
                        text: "x",
                        col_hdr: false,
                        row_hdr: false,
                        bbox: None,
                        ref_item: None,
                        align: 0,
                    }),
                );
            }
        });
    });
    assert_invalid(&overlap.into_bytes(), "#/tables/0", "overlapping");

    // Degenerate dimensions (num_rows = 2, num_cols = 0).
    let mut degen = ProtoBuf::new();
    degen.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    degen.msg(9, |t| {
        t.str_val(1, "#/tables/0").msg(12, |d| {
            d.int32(2, 2).int32(3, 0);
        });
    });
    assert_invalid(&degen.into_bytes(), "#/tables/0", "degenerate");
}

#[test]
fn refuses_non_finite_bboxes_and_non_positive_page_numbers() {
    // NaN bbox coordinate.
    let nan_prov = enc_prov_page(1, Some(&enc_bbox(0.0, f64::NAN, 10.0, 20.0, 1)));
    let mut nan_doc = ProtoBuf::new();
    nan_doc.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let spec = TextBaseSpec { prov: &[nan_prov], ..TextBaseSpec::simple("#/texts/0", 17, "hello") };
    nan_doc.raw_bytes(7, &enc_wrapped_text(6, &spec, |_| {}));
    assert_invalid(&nan_doc.into_bytes(), "#/texts/0", "not finite");

    // page_no = 0 with bbox (proto3 omits 0 on wire).
    let zero_page_prov = enc_prov_page(0, Some(&enc_bbox(1.0, 2.0, 3.0, 4.0, 1)));
    let mut zero_doc = ProtoBuf::new();
    zero_doc.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let spec0 = TextBaseSpec { prov: &[zero_page_prov], ..TextBaseSpec::simple("#/texts/0", 17, "hello") };
    zero_doc.raw_bytes(7, &enc_wrapped_text(6, &spec0, |_| {}));
    assert_invalid(&zero_doc.into_bytes(), "#/texts/0", "page_no");

    // Negative page_no = -2.
    let neg_prov = enc_prov_page(-2, None);
    let mut neg_doc = ProtoBuf::new();
    neg_doc.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let spec_neg = TextBaseSpec { prov: &[neg_prov], ..TextBaseSpec::simple("#/texts/0", 17, "hello") };
    neg_doc.raw_bytes(7, &enc_wrapped_text(6, &spec_neg, |_| {}));
    assert_invalid(&neg_doc.into_bytes(), "#/texts/0", "page_no");
}

#[test]
fn refuses_inverted_or_half_set_media_timestamps_and_bad_media_refs() {
    // Inverted TrackSource (end_time < start_time).
    let inv_src = enc_source_track(Some(12.5), Some(4.0), Some("Speaker 1"));
    let mut inv_doc = ProtoBuf::new();
    inv_doc.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let spec = TextBaseSpec { sources: &[inv_src], ..TextBaseSpec::simple("#/texts/0", 17, "cue") };
    inv_doc.raw_bytes(7, &enc_wrapped_text(6, &spec, |_| {}));
    assert_invalid(&inv_doc.into_bytes(), "#/texts/0", "inverted");

    // Half-set TrackSource (start_time without end_time).
    let half_src = enc_source_track(Some(1.0), None, None);
    let mut half_doc = ProtoBuf::new();
    half_doc.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let spec_h = TextBaseSpec { sources: &[half_src], ..TextBaseSpec::simple("#/texts/0", 17, "cue") };
    half_doc.raw_bytes(7, &enc_wrapped_text(6, &spec_h, |_| {}));
    assert_invalid(&half_doc.into_bytes(), "#/texts/0", "both start_time and end_time");

    // Inverted ProvenanceItem.time (end_ms < start_ms).
    let inv_time = enc_prov_time(5000.0, 2000.0, None);
    let mut time_doc = ProtoBuf::new();
    time_doc.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    let spec_t = TextBaseSpec { prov: &[inv_time], ..TextBaseSpec::simple("#/texts/0", 17, "cue") };
    time_doc.raw_bytes(7, &enc_wrapped_text(6, &spec_t, |_| {}));
    assert_invalid(&time_doc.into_bytes(), "#/texts/0", "inverted");

    // TrackItem with forbidden data: URI in MediaRef.
    let mut bad_track = ProtoBuf::new();
    bad_track.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tracks/0"]));
    bad_track.msg(33, |tr| {
        tr.str_val(1, "#/tracks/0").int32(6, 35).msg(15, |m| {
            m.int32(1, 1).str_val(2, "data:audio/mp3;base64,AAAA");
        });
    });
    assert_invalid(&bad_track.into_bytes(), "#/tracks/0", "data:");
}

#[test]
fn refuses_orphaned_arena_items_and_parent_child_mismatches() {
    // 1. Unreferenced #/texts/1 omitted from #/body.children.
    let mut orphan_txt = ProtoBuf::new();
    orphan_txt.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    orphan_txt.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "linked"), |_| {}));
    orphan_txt.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/1", 17, "orphaned"), |_| {}));
    assert_invalid(&orphan_txt.into_bytes(), "#/texts/1", "unreferenced");

    // 2. Unreferenced #/tables/0 omitted from #/body.children.
    let mut orphan_tbl = ProtoBuf::new();
    orphan_tbl.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    orphan_tbl.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "linked"), |_| {}));
    orphan_tbl.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21);
    });
    assert_invalid(&orphan_tbl.into_bytes(), "#/tables/0", "unreferenced");

    // 3. Disconnected group->text island (#/groups/0 <-> #/texts/1) unreachable from #/body.
    let mut island = ProtoBuf::new();
    island.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
    island.raw_bytes(6, &enc_group("#/groups/0", 4, 1, &["#/texts/1"]));
    island.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "body text"), |_| {}));
    let island_t1 = TextBaseSpec { parent: Some("#/groups/0"), ..TextBaseSpec::simple("#/texts/1", 17, "island") };
    island.raw_bytes(7, &enc_wrapped_text(6, &island_t1, |_| {}));
    assert_invalid(&island.into_bytes(), "#/groups/0", "unreferenced");

    // 4. Parent-child mismatch: #/texts/0 is in #/body.children, yet declares parent = "#/groups/0".
    let mut bad_parent = ProtoBuf::new();
    bad_parent.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/groups/0", "#/texts/0"]));
    bad_parent.raw_bytes(6, &enc_group_parent("#/groups/0", Some("#/body"), 4, 1, &[]));
    let mismatched = TextBaseSpec { parent: Some("#/groups/0"), ..TextBaseSpec::simple("#/texts/0", 17, "wrong") };
    bad_parent.raw_bytes(7, &enc_wrapped_text(6, &mismatched, |_| {}));
    assert_invalid(&bad_parent.into_bytes(), "#/texts/0", "parent");

    // 5. Root #/body cannot declare a parent.
    let mut root_parent = ProtoBuf::new();
    root_parent.raw_bytes(5, &enc_group_parent("#/body", Some("#/groups/0"), 0, 1, &[]));
    root_parent.raw_bytes(6, &enc_group("#/groups/0", 4, 1, &[]));
    assert_invalid(&root_parent.into_bytes(), "#/body", "parent");

    // 6. Rich TableCell.ref target declaring wrong parent, plus duplicate TableCell.ref in one table.
    let mut rich_not_owned = ProtoBuf::new();
    rich_not_owned.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/groups/0", "#/tables/0"]));
    rich_not_owned.raw_bytes(6, &enc_group("#/groups/0", 4, 1, &[]));
    let bad_cell_txt = TextBaseSpec { parent: Some("#/groups/0"), ..TextBaseSpec::simple("#/texts/0", 17, "cell") };
    rich_not_owned.raw_bytes(7, &enc_wrapped_text(6, &bad_cell_txt, |_| {}));
    rich_not_owned.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 1);
            d.raw_bytes(
                1,
                &enc_cell(&CellSpec { ref_item: Some("#/texts/0"), ..CellSpec::new(0, 0, 1, 1, "", false, false, 0) }),
            );
        });
    });
    assert_invalid(&rich_not_owned.into_bytes(), "#/texts/0", "parent");

    let mut dup_cell_ref = ProtoBuf::new();
    dup_cell_ref.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    dup_cell_ref.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/0", 17, "shared"), |_| {}));
    dup_cell_ref.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 2);
            for col in [0, 1] {
                d.raw_bytes(
                    1,
                    &enc_cell(&CellSpec {
                        ref_item: Some("#/texts/0"),
                        ..CellSpec::new(0, col, 1, 1, "", false, false, 0)
                    }),
                );
            }
        });
    });
    assert_invalid(&dup_cell_ref.into_bytes(), "#/tables/0", "duplicate");
}

#[test]
fn refuses_unsupported_non_text_or_group_targets_in_table_and_graph_cells() {
    // 1. TableCell.ref targeting #/pictures/0 directly.
    let mut tbl_pic = ProtoBuf::new();
    tbl_pic.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    tbl_pic.msg(8, |p| {
        p.str_val(1, "#/pictures/0").int32(6, 18);
    });
    tbl_pic.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 1);
            d.raw_bytes(
                1,
                &enc_cell(&CellSpec {
                    ref_item: Some("#/pictures/0"),
                    ..CellSpec::new(0, 0, 1, 1, "", false, false, 0)
                }),
            );
        });
    });
    assert_invalid(&tbl_pic.into_bytes(), "#/pictures/0", "unsupported");

    // 2. TableCell.ref targeting #/groups/0 which nests #/tables/1.
    let mut nested_tbl = ProtoBuf::new();
    nested_tbl.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    nested_tbl.raw_bytes(6, &enc_group("#/groups/0", 4, 1, &["#/tables/1"]));
    nested_tbl.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(6, 21).msg(12, |d| {
            d.int32(2, 1).int32(3, 1);
            d.raw_bytes(
                1,
                &enc_cell(&CellSpec { ref_item: Some("#/groups/0"), ..CellSpec::new(0, 0, 1, 1, "", false, false, 0) }),
            );
        });
    });
    nested_tbl.msg(9, |t| {
        t.str_val(1, "#/tables/1").int32(6, 21);
    });
    assert_invalid(&nested_tbl.into_bytes(), "#/tables/1", "unsupported");

    // 3. GraphCell.item_ref targeting #/pictures/0.
    let mut kv_pic = ProtoBuf::new();
    kv_pic.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/key_value_items/0"]));
    kv_pic.msg(8, |p| {
        p.str_val(1, "#/pictures/0").int32(6, 18);
    });
    kv_pic.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 1).str_val(3, "Figure");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 2).raw_bytes(6, &enc_ref("#/pictures/0"));
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });
    assert_invalid(&kv_pic.into_bytes(), "#/pictures/0", "unsupported");
}

#[test]
fn refuses_inverted_bboxes_bottom_left_without_page_height_and_bad_charspans() {
    let build_single_text = |text: &str, prov: Vec<u8>, page_height: Option<f64>| {
        let mut pb = ProtoBuf::new();
        if let Some(h) = page_height {
            pb.msg(12, |entry| {
                entry.int32(1, 1).msg(2, |pg| {
                    pg.msg(1, |sz| {
                        sz.f64_val(1, 612.0).f64_val(2, h);
                    })
                    .int32(3, 1);
                });
            });
        }
        pb.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/texts/0"]));
        let spec = TextBaseSpec { prov: std::slice::from_ref(&prov), ..TextBaseSpec::simple("#/texts/0", 17, text) };
        pb.raw_bytes(7, &enc_wrapped_text(6, &spec, |_| {}));
        pb.into_bytes()
    };

    // Inverted l > r.
    assert_invalid(
        &build_single_text("hi", enc_prov_page(1, Some(&enc_bbox(200.0, 10.0, 100.0, 30.0, 1))), None),
        "#/texts/0",
        "inverted",
    );
    // TopLeft (origin=1) and Unspecified (origin=0) with t > b.
    for origin in [0, 1] {
        assert_invalid(
            &build_single_text("hi", enc_prov_page(1, Some(&enc_bbox(10.0, 80.0, 100.0, 40.0, origin))), None),
            "#/texts/0",
            "inverted",
        );
    }
    // BottomLeft (origin=2) with b > t (even when positive page height is present).
    assert_invalid(
        &build_single_text("hi", enc_prov_page(1, Some(&enc_bbox(10.0, 100.0, 200.0, 150.0, 2))), Some(800.0)),
        "#/texts/0",
        "inverted",
    );
    // BottomLeft without pages[1] entry or with zero page height.
    assert_invalid(
        &build_single_text("hi", enc_prov_page(1, Some(&enc_bbox(10.0, 700.0, 200.0, 680.0, 2))), None),
        "#/texts/0",
        "size.height > 0",
    );
    assert_invalid(
        &build_single_text("hi", enc_prov_page(1, Some(&enc_bbox(10.0, 700.0, 200.0, 680.0, 2))), Some(0.0)),
        "#/texts/0",
        "size.height > 0",
    );

    // Invalid charspans: negative start, inverted end < start, and end exceeding scalar count (6 chars in "Café 🚀", 10 UTF-8 bytes).
    for bad_cs in [(-1, 3), (4, 2), (0, 7)] {
        assert_invalid(
            &build_single_text("Café 🚀", enc_prov_charspan(None, None, Some(bad_cs)), None),
            "#/texts/0",
            "charspan",
        );
    }
}
