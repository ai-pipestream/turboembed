//! End-to-end gRPC progressive pipeline tests for multi-page `#/body`
//! interleaved furniture inside open sections, container `Boilerplate`
//! isolation, empty-text `ListItem` implicit `Block::List` wrapping, `1-to-K`
//! nested-group `GraphData`, duplicate `GraphCell.item_ref` refusals, and
//! whitespace-inline `GraphCell` out-of-range `charspan` refusals.

use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{Block, Boilerplate, BoilerplateKind, Chunks, KeyValuePairs, Structure};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, ChunkBudget, OffsetMode, TypedResultOptions};
use turbo_kserve::results::document::codecs;

use crate::pipestream_progressive::common;
use crate::pipestream_progressive::fixtures::{Wire, bbox_msg, prov_bbox, ref_msg, run_progressive, text_item};

fn append_body_items(doc: &mut Wire) {
    let p1 = prov_bbox(1, 50.0, 80.0, 520.0, 120.0, 1);
    let p2 = prov_bbox(2, 50.0, 80.0, 520.0, 120.0, 1);

    doc.bytes_val(7, &text_item(1, "#/texts/0", 23, 1, "Multi-Page Report", Some(&p1), None));
    doc.bytes_val(7, &text_item(2, "#/texts/1", 20, 1, "1. Operations", Some(&p1), Some(1)));
    doc.bytes_val(
        7,
        &text_item(6, "#/texts/2", 17, 1, "Page one operations paragraph continues after break.", Some(&p1), None),
    );
    doc.bytes_val(7, &text_item(6, "#/texts/3", 15, 2, "Footer Page 1", Some(&p1), None));
    doc.bytes_val(7, &text_item(6, "#/texts/4", 16, 2, "Header Page 2", Some(&p2), None));
    doc.bytes_val(
        7,
        &text_item(6, "#/texts/5", 17, 1, "Page two operations paragraph remains in section one.", Some(&p2), None),
    );
    doc.bytes_val(7, &text_item(3, "#/texts/6", 14, 2, "(continued)", None, None));
    doc.bytes_val(7, &text_item(3, "#/texts/7", 14, 1, "First active operational check.", None, None));
    doc.bytes_val(7, &text_item(3, "#/texts/8", 14, 1, "Second active operational check.", None, None));

    // Empty-text ListItem (#/texts/9) outside an explicit List group with two child paragraphs.
    doc.msg(7, |bt| {
        bt.msg(3, |li| {
            li.msg(1, |base| {
                base.str_val(1, "#/texts/9")
                    .int32(4, 1)
                    .int32(6, 14)
                    .str_val(8, "  ")
                    .str_val(9, "  ")
                    .bytes_val(3, &ref_msg("#/texts/10"))
                    .bytes_val(3, &ref_msg("#/texts/11"));
            });
        });
    });
    for (idx, txt) in [(10, "Empty list item first paragraph."), (11, "Empty list item second paragraph.")] {
        doc.msg(7, |bt| {
            bt.msg(6, |ti| {
                ti.msg(1, |base| {
                    base.str_val(1, &format!("#/texts/{idx}"))
                        .bytes_val(2, &ref_msg("#/texts/9"))
                        .int32(4, 1)
                        .int32(6, 17)
                        .str_val(8, txt)
                        .str_val(9, txt);
                });
            });
        });
    }
    doc.bytes_val(7, &text_item(2, "#/texts/12", 20, 1, "2. Audit Summary", Some(&p2), Some(1)));
    doc.bytes_val(7, &text_item(6, "#/texts/13", 17, 1, "Audit summary concludes on page two.", Some(&p2), None));
}

fn append_fanout_kv(doc: &mut Wire) {
    doc.msg(6, |g| {
        g.str_val(1, "#/groups/1").bytes_val(2, &ref_msg("#/key_value_items/0")).bytes_val(3, &ref_msg("#/groups/2"));
    });
    doc.msg(6, |g| {
        g.str_val(1, "#/groups/2").bytes_val(2, &ref_msg("#/groups/1")).bytes_val(3, &ref_msg("#/texts/14"));
    });
    doc.msg(7, |bt| {
        bt.msg(6, |ti| {
            ti.msg(1, |base| {
                base.str_val(1, "#/texts/14")
                    .bytes_val(2, &ref_msg("#/groups/2"))
                    .int32(4, 1)
                    .int32(6, 17)
                    .str_val(8, "Region")
                    .str_val(9, "Region");
            });
        });
    });
    doc.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(4, 1).int32(6, 13).bytes_val(3, &ref_msg("#/groups/1")).msg(
            12,
            |g| {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, 0).bytes_val(6, &ref_msg("#/groups/1"));
                });
                for (cid, val) in [(1, "EMEA"), (2, "APAC"), (3, "AMER")] {
                    g.msg(1, |c| {
                        c.int32(1, 2).int32(2, cid).str_val(3, val);
                    });
                    g.msg(2, |l| {
                        l.int32(1, 1).int32(2, 0).int32(3, cid);
                    });
                }
            },
        );
    });
}

fn build_round3_progressive_doc() -> Vec<u8> {
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(3, "round3-multipage.pdf");
    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1);
        for r in [
            "#/texts/0",
            "#/texts/1",
            "#/texts/2",
            "#/texts/3",
            "#/texts/4",
            "#/texts/5",
            "#/groups/0",
            "#/texts/9",
            "#/texts/12",
            "#/texts/13",
            "#/key_value_items/0",
        ] {
            body.bytes_val(3, &ref_msg(r));
        }
    });
    doc.msg(6, |g| {
        g.str_val(1, "#/groups/0")
            .int32(4, 1)
            .int32(7, 1)
            .bytes_val(3, &ref_msg("#/texts/6"))
            .bytes_val(3, &ref_msg("#/texts/7"))
            .bytes_val(3, &ref_msg("#/texts/8"));
    });
    append_body_items(&mut doc);
    append_fanout_kv(&mut doc);
    doc.b
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_multipage_body_interleaved_furniture_and_1_to_k_graph_succeed_end_to_end() {
    let (server, mut client) = common::serve().await;
    let payload = build_round3_progressive_doc();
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
            doc_id: "pipestream-round3-multipage".into(),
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
    let st = imported.get::<Structure>().unwrap();
    let bp = imported.get::<Boilerplate<Structure>>().unwrap();

    let flagged_kinds: Vec<(Block, Option<BoilerplateKind>)> =
        bp.flagged().map(|ix| (st.kind[ix.get()], bp.kind[ix.get()])).collect();
    assert_eq!(
        flagged_kinds,
        vec![
            (Block::PageFooter, Some(BoilerplateKind::Footer)),
            (Block::PageHeader, Some(BoilerplateKind::Header)),
            (Block::ListItem, Some(BoilerplateKind::Template)),
        ]
    );
    for (i, &k) in st.kind.iter().enumerate() {
        if matches!(k, Block::Section | Block::List) {
            assert_eq!(bp.kind[i], None, "container block {i} ({k:?}) must not be flagged as boilerplate");
        }
    }

    let chunks = imported.get::<Chunks>().unwrap();
    let src = imported.source();
    for (ix, sp) in chunks.spans.iter() {
        if chunks.level[ix.get()] == 0 {
            let text = &src[sp.range()];
            assert!(!(text.contains("1. Operations") && text.contains("2. Audit Summary")), "chunk={text:?}");
        }
    }

    let kv = imported.get::<KeyValuePairs>().unwrap();
    let pairs: Vec<(&str, &str)> = kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
    assert_eq!(pairs, vec![("Region", "EMEA"), ("Region", "APAC"), ("Region", "AMER")]);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_refuses_duplicate_graph_cell_item_refs_and_whitespace_cell_oob_charspans() {
    let (server, mut client) = common::serve().await;

    // 1. Duplicate GraphCell.item_ref on #/key_value_items/0 claiming #/texts/0 twice.
    let mut dup_kv = Wire::default();
    dup_kv.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/key_value_items/0"));
    });
    dup_kv.bytes_val(7, &text_item(6, "#/texts/0", 17, 1, "Shared", None, None));
    dup_kv.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(6, 13).msg(12, |g| {
            for cid in [1, 2] {
                g.msg(1, |c| {
                    c.int32(1, cid).int32(2, cid).bytes_val(6, &ref_msg("#/texts/0"));
                });
            }
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });

    // 2. FormItem (#/form_items/0) with whitespace-only GraphCell.text ("     ") + item_ref ("OK") + charspan [0, 4).
    let mut oob_form = Wire::default();
    oob_form.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/form_items/0"));
    });
    oob_form.bytes_val(7, &text_item(6, "#/texts/0", 17, 1, "OK", None, None));
    let mut bad_prov = Wire::default();
    bad_prov.int32(1, 1).bytes_val(2, &bbox_msg(10.0, 20.0, 60.0, 40.0, 1)).msg(3, |cs| {
        cs.int32(2, 4);
    });
    oob_form.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").int32(6, 9).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 1).str_val(3, "Field");
            });
            g.msg(1, |c| {
                c.int32(1, 2)
                    .int32(2, 2)
                    .str_val(3, "     ")
                    .bytes_val(5, &bad_prov.b)
                    .bytes_val(6, &ref_msg("#/texts/0"));
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });

    for (payload, want_owner, want_detail) in
        [(dup_kv.b, "#/key_value_items/0", "#/texts/0"), (oob_form.b, "#/form_items/0", "charspan")]
    {
        let err = client
            .analyze_document_progressive(AnalyzePipelineRequest { pipestream_document: payload, ..Default::default() })
            .await
            .expect_err("expected INVALID_ARGUMENT refusal");
        assert_eq!(err.code(), Code::InvalidArgument);
        assert!(err.message().contains(want_owner), "expected {want_owner:?} in {:?}", err.message());
        assert!(err.message().contains(want_detail), "expected {want_detail:?} in {:?}", err.message());
        assert_eq!(
            err.metadata().get("turbo-code").and_then(|v| v.to_str().ok()),
            Some(TURBO_E_INVALID_ARGUMENT.to_string().as_str())
        );
        assert_eq!(err.metadata().get("turbo-field").and_then(|v| v.to_str().ok()), Some("21"));
    }
    server.stop().await;
}
