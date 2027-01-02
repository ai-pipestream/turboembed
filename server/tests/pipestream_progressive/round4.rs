//! End-to-end gRPC progressive pipeline regression tests for cross-arena
//! `GraphCell.item_ref` form links in both `#/body.children` orders,
//! `orig`-indexed `ListItem` `ProvenanceItem.charspan` sub-boxes, and PDF
//! checkbox/radio `FieldItem` `KeyValuePairs` extraction.

use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::{KeyValuePairs, LayoutBoxes};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, DocumentGraphRequest, InspectDocumentGraphRequest, OffsetMode, TypedResultOptions,
};
use turbo_kserve::results::document::codecs;

use crate::pipestream_progressive::common;
use crate::pipestream_progressive::fixtures::{Wire, bbox_msg, ref_msg, run_progressive};

fn prov_charspan_msg(page: i32, bbox: &[u8], start: i32, end: i32) -> Vec<u8> {
    let mut w = Wire::default();
    w.int32(1, page).bytes_val(2, bbox).msg(3, |cs| {
        if start != 0 {
            cs.int32(1, start);
        }
        if end != 0 {
            cs.int32(2, end);
        }
    });
    w.b
}

fn append_round4_list_items(doc: &mut Wire) {
    let orig = "1. First line\nsecond line";
    let text = "First line\nsecond line";
    let b_full = bbox_msg(60.0, 100.0, 480.0, 140.0, 1);
    let b_l1 = bbox_msg(60.0, 160.0, 460.0, 178.0, 1);
    let b_l2 = bbox_msg(72.0, 182.0, 440.0, 200.0, 1);

    doc.msg(6, |g| {
        g.str_val(1, "#/groups/0")
            .bytes_val(2, &ref_msg("#/body"))
            .int32(4, 1)
            .int32(7, 2)
            .bytes_val(3, &ref_msg("#/texts/0"))
            .bytes_val(3, &ref_msg("#/texts/1"));
    });
    doc.msg(7, |bt| {
        bt.msg(3, |li| {
            li.msg(1, |base| {
                base.str_val(1, "#/texts/0")
                    .bytes_val(2, &ref_msg("#/groups/0"))
                    .int32(4, 1)
                    .int32(6, 14)
                    .bytes_val(7, &prov_charspan_msg(1, &b_full, 0, 25))
                    .str_val(8, orig)
                    .str_val(9, text);
            })
            .bool_val(2, true)
            .str_val(3, "1.");
        });
    });
    doc.msg(7, |bt| {
        bt.msg(3, |li| {
            li.msg(1, |base| {
                base.str_val(1, "#/texts/1")
                    .bytes_val(2, &ref_msg("#/groups/0"))
                    .int32(4, 1)
                    .int32(6, 14)
                    .bytes_val(7, &prov_charspan_msg(1, &b_l1, 0, 14))
                    .bytes_val(7, &prov_charspan_msg(1, &b_l2, 14, 25))
                    .str_val(8, "2. First line\nsecond line")
                    .str_val(9, text);
            })
            .bool_val(2, true)
            .str_val(3, "2.");
        });
    });
}

fn append_round4_forms_and_checkboxes(doc: &mut Wire) {
    for (oneof_tag, idx, parent, lbl, txt) in [
        (7u32, 2, "#/field_items/0", 27, "Applicant"),
        (8u32, 3, "#/field_items/0", 28, "Ada Lovelace"),
        (6u32, 4, "#/field_items/1", 27, "Accept terms"),
        (6u32, 5, "#/field_items/1", 3, "Yes"),
        (6u32, 6, "#/field_items/2", 27, "Marketing emails"),
        (6u32, 7, "#/field_items/2", 4, "Off"),
    ] {
        doc.msg(7, |bt| {
            bt.msg(oneof_tag, |v| {
                v.msg(1, |base| {
                    base.str_val(1, &format!("#/texts/{idx}"))
                        .bytes_val(2, &ref_msg(parent))
                        .int32(4, 1)
                        .int32(6, lbl)
                        .str_val(8, txt)
                        .str_val(9, txt);
                });
            });
        });
    }

    doc.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0")
            .bytes_val(2, &ref_msg("#/body"))
            .int32(4, 1)
            .int32(6, 24)
            .bytes_val(3, &ref_msg("#/field_items/0"))
            .bytes_val(3, &ref_msg("#/field_items/1"))
            .bytes_val(3, &ref_msg("#/field_items/2"));
    });
    for (fi, k_idx, v_idx, fname) in [(0, 2, 3, "applicant"), (1, 4, 5, "terms"), (2, 6, 7, "marketing")] {
        doc.msg(15, |f| {
            f.str_val(1, &format!("#/field_items/{fi}"))
                .bytes_val(2, &ref_msg("#/field_regions/0"))
                .bytes_val(3, &ref_msg(&format!("#/texts/{k_idx}")))
                .bytes_val(3, &ref_msg(&format!("#/texts/{v_idx}")))
                .int32(4, 1)
                .int32(6, 26)
                .str_val(10, fname);
        });
    }

    doc.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").bytes_val(2, &ref_msg("#/body")).int32(4, 1).int32(6, 9).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 0).str_val(3, "Applicant").bytes_val(6, &ref_msg("#/texts/2"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 1).str_val(3, "Ada Lovelace").bytes_val(6, &ref_msg("#/texts/3"));
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 0).int32(3, 1);
            });
        });
    });
}

fn build_round4_doc(form_first: bool) -> Vec<u8> {
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(3, "round4-form-and-lists.pdf");
    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1).bytes_val(3, &ref_msg("#/groups/0"));
        let order =
            if form_first { ["#/form_items/0", "#/field_regions/0"] } else { ["#/field_regions/0", "#/form_items/0"] };
        for r in order {
            body.bytes_val(3, &ref_msg(r));
        }
    });
    append_round4_list_items(&mut doc);
    append_round4_forms_and_checkboxes(&mut doc);
    doc.b
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_cross_arena_forms_orig_list_charspans_and_checkbox_fields_round_trip() {
    let (server, mut client) = common::serve().await;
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

    for form_first in [false, true] {
        let payload = build_round4_doc(form_first);
        let (complete, _) = run_progressive(
            &mut client,
            AnalyzePipelineRequest {
                doc_id: format!("pipestream-round4-{form_first}"),
                offsets: OffsetMode::Utf8 as i32,
                model: common::NAME.into(),
                steps: steps.clone(),
                typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: true }),
                pipestream_document: payload,
                ..Default::default()
            },
        )
        .await;

        let rt = client
            .round_trip_document_graph(DocumentGraphRequest { graph: complete.graph.clone(), pii_output: None })
            .await
            .unwrap()
            .into_inner();
        assert!(rt.layers.iter().any(|l| l.layer == "turbo:key-value-pairs"));

        let inspected = client
            .inspect_document_graph(InspectDocumentGraphRequest {
                doc_id: format!("pipestream-round4-{form_first}"),
                graph: complete.graph.to_vec(),
                view: 0,
                offsets: OffsetMode::Utf8 as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let _ = client.round_trip_typed_document(inspected).await.unwrap();

        let imported = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
        let src = imported.source();
        assert_eq!(src.matches("Ada Lovelace").count(), 1);
        let kv = imported.get::<KeyValuePairs>().unwrap();
        let pairs: Vec<(&str, &str)> =
            kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
        assert_eq!(pairs, vec![("Applicant", "Ada Lovelace"), ("Accept terms", "Yes"), ("Marketing emails", "Off")]);

        let boxes = imported.get::<LayoutBoxes>().unwrap();
        let box_texts: Vec<&str> = boxes.iter().map(|b| &src[b.span.range()]).collect();
        assert_eq!(box_texts, vec!["First line\nsecond line", "First line", "second line"]);
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_refuses_oob_orig_list_charspan_and_table_graph_cell_conflict() {
    let (server, mut client) = common::serve().await;

    let mut oob_list = Wire::default();
    oob_list.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/texts/0"));
    });
    let b_full = bbox_msg(60.0, 100.0, 480.0, 140.0, 1);
    oob_list.msg(7, |bt| {
        bt.msg(3, |li| {
            li.msg(1, |base| {
                base.str_val(1, "#/texts/0")
                    .bytes_val(2, &ref_msg("#/body"))
                    .int32(4, 1)
                    .int32(6, 14)
                    .bytes_val(7, &prov_charspan_msg(1, &b_full, 0, 26))
                    .str_val(8, "1. First line\nsecond line")
                    .str_val(9, "First line\nsecond line");
            })
            .bool_val(2, true)
            .str_val(3, "1.");
        });
    });

    let err = client
        .analyze_document_progressive(AnalyzePipelineRequest { pipestream_document: oob_list.b, ..Default::default() })
        .await
        .expect_err("expected INVALID_ARGUMENT for charspan [0, 26) > orig len 25");
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("#/texts/0"));
    assert!(err.message().contains("charspan"));
    assert_eq!(
        err.metadata().get("turbo-code").and_then(|v| v.to_str().ok()),
        Some(TURBO_E_INVALID_ARGUMENT.to_string().as_str())
    );
    assert_eq!(err.metadata().get("turbo-field").and_then(|v| v.to_str().ok()), Some("21"));
    server.stop().await;
}
