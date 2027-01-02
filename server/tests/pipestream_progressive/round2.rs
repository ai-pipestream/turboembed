//! End-to-end gRPC progressive pipeline tests verifying page-only provenance
//! citation integrity, multi-entry & `charspan` layout boxes, nested `Group`
//! cell extraction, and field-21 structural refusals.

use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{KeyValuePairs, LayoutBoxes, PageBoundingBox};
use turbo_chunker::ChunkCitations;
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, ChunkBudget, OffsetMode, TypedResultOptions};
use turbo_kserve::results::document::codecs;

use crate::pipestream_progressive::common;
use crate::pipestream_progressive::fixtures::{Wire, bbox_msg, prov_bbox, ref_msg, run_progressive, text_item};

fn append_nested_group_cells(doc: &mut Wire) {
    doc.msg(6, |g| {
        g.str_val(1, "#/groups/0").bytes_val(2, &ref_msg("#/tables/0")).bytes_val(3, &ref_msg("#/groups/1"));
    });
    doc.msg(6, |g| {
        g.str_val(1, "#/groups/1")
            .bytes_val(2, &ref_msg("#/groups/0"))
            .bytes_val(3, &ref_msg("#/texts/4"))
            .bytes_val(3, &ref_msg("#/texts/5"));
    });
    doc.msg(6, |g| {
        g.str_val(1, "#/groups/2").bytes_val(2, &ref_msg("#/key_value_items/0")).bytes_val(3, &ref_msg("#/groups/3"));
    });
    doc.msg(6, |g| {
        g.str_val(1, "#/groups/3")
            .bytes_val(2, &ref_msg("#/groups/2"))
            .bytes_val(3, &ref_msg("#/texts/6"))
            .bytes_val(3, &ref_msg("#/texts/7"));
    });
}

fn append_table_and_kv_owners(doc: &mut Wire) {
    for (idx, parent, txt) in [
        (4, "#/groups/1", "Nested"),
        (5, "#/groups/1", "Cell 🚀"),
        (6, "#/groups/3", "Geneva"),
        (7, "#/groups/3", "Campus"),
    ] {
        doc.msg(7, |bt| {
            bt.msg(6, |ti| {
                ti.msg(1, |base| {
                    base.str_val(1, &format!("#/texts/{idx}"))
                        .bytes_val(2, &ref_msg(parent))
                        .int32(4, 1)
                        .int32(6, 17)
                        .str_val(8, txt)
                        .str_val(9, txt);
                });
            });
        });
    }
    doc.msg(9, |tbl| {
        tbl.str_val(1, "#/tables/0")
            .int32(4, 1)
            .int32(6, 21)
            .bytes_val(3, &ref_msg("#/groups/0"))
            .bytes_val(7, &prov_bbox(1, 20.0, 200.0, 580.0, 500.0, 1))
            .msg(12, |d| {
                d.int32(2, 1).int32(3, 2);
                d.msg(1, |c| {
                    c.int32(4, 0).int32(6, 0).str_val(8, "HeaderA").bool_val(9, true);
                });
                d.msg(1, |c| {
                    c.int32(4, 0).int32(6, 1).bytes_val(13, &ref_msg("#/groups/0"));
                });
            });
    });
    doc.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(4, 1).int32(6, 13).bytes_val(3, &ref_msg("#/groups/2")).msg(
            12,
            |g| {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, 1).str_val(3, "Site");
                });
                g.msg(1, |c| {
                    c.int32(1, 2).int32(2, 2).bytes_val(6, &ref_msg("#/groups/2"));
                });
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, 1).int32(3, 2);
                });
            },
        );
    });
}

fn build_provenance_and_nested_group_doc() -> Vec<u8> {
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(3, "round2-provenance.pdf");
    doc.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1);
        for r in ["#/texts/0", "#/texts/1", "#/texts/2", "#/texts/3", "#/tables/0", "#/key_value_items/0"] {
            body.bytes_val(3, &ref_msg(r));
        }
    });
    append_nested_group_cells(&mut doc);

    let mut p2_only = Wire::default();
    p2_only.int32(1, 2);
    doc.bytes_val(7, &text_item(6, "#/texts/0", 16, 1, "Page two header.", Some(&p2_only.b), None));

    let p2_real = prov_bbox(2, 100.0, 120.0, 300.0, 160.0, 1);
    doc.bytes_val(7, &text_item(6, "#/texts/1", 17, 1, "Boxed sentence on page two.", Some(&p2_real), None));

    let mut cs1 = Wire::default();
    cs1.int32(1, 1).bytes_val(2, &bbox_msg(50.0, 750.0, 400.0, 720.0, 2)).msg(3, |cs| {
        cs.int32(2, 14);
    });
    let mut cs2 = Wire::default();
    cs2.int32(1, 2).bytes_val(2, &bbox_msg(50.0, 40.0, 400.0, 70.0, 1)).msg(3, |cs| {
        cs.int32(1, 15).int32(2, 29);
    });
    doc.msg(7, |bt| {
        bt.msg(6, |ti| {
            ti.msg(1, |base| {
                base.str_val(1, "#/texts/2")
                    .int32(4, 1)
                    .int32(6, 17)
                    .bytes_val(7, &cs1.b)
                    .bytes_val(7, &cs2.b)
                    .str_val(8, "First page one Second page two")
                    .str_val(9, "First page one Second page two");
            });
        });
    });

    let mut cs_only = Wire::default();
    cs_only.msg(3, |cs| {
        cs.int32(1, 0).int32(2, 8);
    });
    doc.bytes_val(7, &text_item(6, "#/texts/3", 17, 1, "Charspan locator paragraph.", Some(&cs_only.b), None));
    append_table_and_kv_owners(&mut doc);
    doc.b
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_preserves_page_only_citations_charspan_boxes_and_nested_group_cells() {
    let (server, mut client) = common::serve().await;
    let payload = build_provenance_and_nested_group_doc();
    let steps: Vec<String> = [
        "turbo:normalize:whitespace",
        "turbo-structure:project",
        "turbo-structure:project-layout",
        "turbo-sentdetect:rules",
        "turbo-tokenize:uax29-untyped",
        "turbo:subwords",
        "turbo:structure-boundaries",
        "turbo:layout-boundaries",
        "turbo:weigh-layout-boundaries",
        "turbo:chunker",
        "turbo:chunk-citations",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();

    let (complete, _) = run_progressive(
        &mut client,
        AnalyzePipelineRequest {
            doc_id: "pipestream-round2-pos".into(),
            offsets: OffsetMode::Utf8 as i32,
            model: common::NAME.into(),
            steps,
            chunk_budget: Some(ChunkBudget { max_tokens: 60, target_tokens: 45, size_weight: 0 }),
            typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: true }),
            pipestream_document: payload,
            ..Default::default()
        },
    )
    .await;

    let imported = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    let src = imported.source();
    assert!(src.contains("Nested Cell 🚀"), "src={src:?}");
    let kv = imported.get::<KeyValuePairs>().unwrap();
    assert_eq!(&src[kv.pairs()[0].value.range()], "Geneva Campus");

    // LayoutBoxes must contain ONLY the 3 real boxes (p2_real + cs1 + cs2), never (0,0,0,0) and never table's parent box!
    let boxes = imported.get::<LayoutBoxes>().unwrap();
    assert_eq!(boxes.spans.len(), 3);
    assert!(boxes.iter().all(|b| b.x0 >= 50.0 && b.y0 >= 40.0));
    let all_pages = boxes.union_boxes_by_page(turbo_analysis::Span::new(0, src.len() as u32));
    assert_eq!(
        all_pages,
        vec![PageBoundingBox::new(1, 50.0, 50.0, 400.0, 80.0), PageBoundingBox::new(2, 50.0, 40.0, 400.0, 160.0),]
    );

    let citations = imported.get::<ChunkCitations>().unwrap();
    for cit in citations.iter() {
        for pbox in &cit.pages {
            assert!(pbox.x0 >= 50.0 && pbox.y0 >= 40.0, "corrupted zero citation box: {pbox:?}");
        }
    }
    assert!(citations.iter().any(|c| c.pages.iter().any(|b| b.page == 1 && b.y0 == 50.0 && b.y1 == 80.0)));
    assert!(citations.iter().any(|c| c.pages.iter().any(|b| b.page == 2 && b.y1 == 160.0 && b.x0 >= 50.0)));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_refuses_orphans_parent_mismatches_inverted_bboxes_and_bad_charspans() {
    let (server, mut client) = common::serve().await;

    // 1. Orphaned #/texts/1 omitted from #/body.
    let mut orphan = Wire::default();
    orphan.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/texts/0"));
    });
    orphan.bytes_val(7, &text_item(6, "#/texts/0", 17, 1, "linked", None, None));
    orphan.bytes_val(7, &text_item(6, "#/texts/1", 17, 1, "orphan", None, None));

    // 2. Parent mismatch (#/texts/0 declares parent #/groups/0 while #/groups/0 has no children).
    let mut bad_parent = Wire::default();
    bad_parent.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/groups/0")).bytes_val(3, &ref_msg("#/texts/0"));
    });
    bad_parent.msg(6, |g| {
        g.str_val(1, "#/groups/0");
    });
    bad_parent.msg(7, |bt| {
        bt.msg(6, |ti| {
            ti.msg(1, |base| {
                base.str_val(1, "#/texts/0").bytes_val(2, &ref_msg("#/groups/0")).str_val(8, "hi").str_val(9, "hi");
            });
        });
    });

    // 3. Inverted TopLeft bbox (t=90 > b=30).
    let mut inv_bbox = Wire::default();
    inv_bbox.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/texts/0"));
    });
    inv_bbox
        .bytes_val(7, &text_item(6, "#/texts/0", 17, 1, "inv", Some(&prov_bbox(1, 10.0, 90.0, 50.0, 30.0, 1)), None));

    // 4. BottomLeft bbox without pages[1].size.height.
    let mut bl_no_h = Wire::default();
    bl_no_h.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/texts/0"));
    });
    bl_no_h.bytes_val(7, &text_item(6, "#/texts/0", 17, 1, "bl", Some(&prov_bbox(1, 10.0, 90.0, 50.0, 30.0, 2)), None));

    // 5. Out-of-range charspan (0..10 on 2-char "hi").
    let mut bad_cs = Wire::default();
    bad_cs.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/texts/0"));
    });
    let mut cs_prov = Wire::default();
    cs_prov.msg(3, |cs| {
        cs.int32(2, 10);
    });
    bad_cs.bytes_val(7, &text_item(6, "#/texts/0", 17, 1, "hi", Some(&cs_prov.b), None));

    for (payload, want_ref) in [
        (orphan.b, "#/texts/1"),
        (bad_parent.b, "#/texts/0"),
        (inv_bbox.b, "#/texts/0"),
        (bl_no_h.b, "#/texts/0"),
        (bad_cs.b, "#/texts/0"),
    ] {
        let err = client
            .analyze_document_progressive(AnalyzePipelineRequest { pipestream_document: payload, ..Default::default() })
            .await
            .expect_err("expected INVALID_ARGUMENT refusal");
        assert_eq!(err.code(), Code::InvalidArgument);
        assert!(err.message().contains(want_ref), "expected {want_ref:?} in {:?}", err.message());
        assert_eq!(
            err.metadata().get("turbo-code").and_then(|v| v.to_str().ok()),
            Some(TURBO_E_INVALID_ARGUMENT.to_string().as_str())
        );
        assert_eq!(err.metadata().get("turbo-field").and_then(|v| v.to_str().ok()), Some("21"));
    }
    server.stop().await;
}
