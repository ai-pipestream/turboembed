//! End-to-end gRPC progressive pipeline regression tests for `GraphPlan`
//! external `item_ref` pairing (two-column, `1-to-2` fan-out, `FieldHeading`
//! `level = 1`, `FieldHint`-separated pairs, mixed external/inline links),
//! value-child `FieldItem` pairing, whitespace-`text` `orig` `charspan`
//! `LayoutBoxes` projection, and cross-`GraphData` unparented duplicate refusals.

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

struct TextSpec<'a> {
    tag: u32,
    self_ref: &'a str,
    parent: Option<&'a str>,
    lbl: i32,
    orig: &'a str,
    text: &'a str,
    prov: Option<&'a [u8]>,
    level: Option<i32>,
}

fn push_text(doc: &mut Wire, s: TextSpec<'_>) {
    doc.msg(7, |bt| {
        bt.msg(s.tag, |v| {
            v.msg(1, |base| {
                base.str_val(1, s.self_ref).int32(4, 1).int32(6, s.lbl).str_val(8, s.orig).str_val(9, s.text);
                if let Some(p) = s.parent {
                    base.bytes_val(2, &ref_msg(p));
                }
                if let Some(pr) = s.prov {
                    base.bytes_val(7, pr);
                }
            });
            if let Some(l) = s.level {
                v.int32(2, l);
            }
        });
    });
}

fn append_round5_texts(doc: &mut Wire) {
    let ada_box = prov_charspan_msg(1, &bbox_msg(20.0, 20.0, 90.0, 38.0, 1), 0, 4);
    let ext_box = prov_charspan_msg(1, &bbox_msg(20.0, 50.0, 110.0, 68.0, 1), 0, 6);
    let fan_box = prov_charspan_msg(1, &bbox_msg(20.0, 80.0, 110.0, 98.0, 1), 0, 6);

    push_text(
        doc,
        TextSpec {
            tag: 6,
            self_ref: "#/texts/0",
            parent: Some("#/body"),
            lbl: 17,
            orig: "Ada ",
            text: "   ",
            prov: Some(&ada_box),
            level: None,
        },
    );
    for (tag, self_ref, parent, lbl, txt, prov, level) in [
        (7u32, "#/texts/1", "#/body", 25, "Reviewer", None, Some(1)),
        (8, "#/texts/2", "#/body", 28, "Grace Hopper", None, None),
        (6, "#/texts/3", "#/body", 27, "KeyA", None, None),
        (6, "#/texts/4", "#/body", 27, "KeyB", None, None),
        (6, "#/texts/5", "#/body", 28, "ValA", None, None),
        (6, "#/texts/6", "#/body", 28, "ValB", None, None),
        (6, "#/texts/7", "#/body", 27, "FanKey", Some(fan_box.as_slice()), None),
        (6, "#/texts/8", "#/body", 28, "FanVal1", None, None),
        (6, "#/texts/9", "#/body", 28, "FanVal2", None, None),
        (6, "#/texts/10", "#/body", 27, "ExtKey", Some(ext_box.as_slice()), None),
        (6, "#/texts/11", "#/field_items/0", 27, "Email", None, None),
        (6, "#/texts/12", "#/field_items/0", 29, "Corporate address", None, None),
        (8, "#/texts/13", "#/field_items/0", 28, "ada@example.com", None, None),
        (8, "#/texts/14", "#/field_items/1", 28, "Acme Corp", None, None),
        (8, "#/texts/15", "#/field_items/2", 28, "CH", None, None),
    ] {
        push_text(doc, TextSpec { tag, self_ref, parent: Some(parent), lbl, orig: txt, text: txt, prov, level });
    }
}

fn append_round5_fields_and_graphs(doc: &mut Wire) {
    let gc_ada_box = prov_charspan_msg(1, &bbox_msg(120.0, 110.0, 190.0, 128.0, 1), 0, 4);

    doc.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0")
            .bytes_val(2, &ref_msg("#/body"))
            .int32(4, 1)
            .int32(6, 24)
            .bytes_val(3, &ref_msg("#/field_items/0"))
            .bytes_val(3, &ref_msg("#/field_items/1"))
            .bytes_val(3, &ref_msg("#/field_items/2"));
    });
    doc.msg(15, |f| {
        f.str_val(1, "#/field_items/0")
            .bytes_val(2, &ref_msg("#/field_regions/0"))
            .bytes_val(3, &ref_msg("#/texts/11"))
            .bytes_val(3, &ref_msg("#/texts/12"))
            .bytes_val(3, &ref_msg("#/texts/13"))
            .int32(4, 1)
            .int32(6, 26);
    });
    doc.msg(15, |f| {
        f.str_val(1, "#/field_items/1")
            .bytes_val(2, &ref_msg("#/field_regions/0"))
            .bytes_val(3, &ref_msg("#/texts/14"))
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "CustomerName");
    });
    doc.msg(15, |f| {
        f.str_val(1, "#/field_items/2")
            .bytes_val(2, &ref_msg("#/field_regions/0"))
            .bytes_val(3, &ref_msg("#/texts/15"))
            .int32(4, 1)
            .int32(6, 26)
            .str_val(10, "Country")
            .str_val(11, "DE")
            .str_val(11, "CH")
            .int32(12, 1);
    });

    doc.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").bytes_val(2, &ref_msg("#/body")).int32(4, 1).int32(6, 13).msg(12, |g| {
            for (cid, lbl, iref) in [
                (0, 1, "#/texts/1"),
                (1, 2, "#/texts/2"),
                (2, 1, "#/texts/3"),
                (3, 1, "#/texts/4"),
                (4, 2, "#/texts/5"),
                (5, 2, "#/texts/6"),
                (6, 1, "#/texts/7"),
                (7, 2, "#/texts/8"),
                (8, 2, "#/texts/9"),
                (9, 1, "#/texts/10"),
            ] {
                g.msg(1, |c| {
                    c.int32(1, lbl).int32(2, cid).bytes_val(6, &ref_msg(iref));
                });
            }
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 10).str_val(3, "   ").str_val(4, "Ada ").bytes_val(5, &gc_ada_box);
            });
            for (src, dst) in [(0, 1), (2, 4), (3, 5), (6, 7), (6, 8), (9, 10)] {
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, src).int32(3, dst);
                });
            }
        });
    });

    doc.msg(11, |fm| {
        fm.str_val(1, "#/form_items/0").bytes_val(2, &ref_msg("#/body")).int32(4, 1).int32(6, 9).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 0).bytes_val(6, &ref_msg("#/texts/11"));
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 1).bytes_val(6, &ref_msg("#/texts/13"));
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 0).int32(3, 1);
            });
        });
    });
}

fn build_round5_doc(graph_first: bool) -> Vec<u8> {
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(3, "round5-graph-plan-and-orig.pdf");
    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1);
        let mut refs = vec![
            "#/texts/0",
            "#/texts/1",
            "#/texts/2",
            "#/texts/3",
            "#/texts/4",
            "#/texts/5",
            "#/texts/6",
            "#/texts/7",
            "#/texts/8",
            "#/texts/9",
            "#/texts/10",
            "#/field_regions/0",
        ];
        if graph_first {
            refs.insert(0, "#/form_items/0");
            refs.insert(0, "#/key_value_items/0");
        } else {
            refs.push("#/key_value_items/0");
            refs.push("#/form_items/0");
        }
        for r in refs {
            body.bytes_val(3, &ref_msg(r));
        }
    });
    append_round5_texts(&mut doc);
    append_round5_fields_and_graphs(&mut doc);
    doc.b
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_graph_plan_office_value_fields_and_whitespace_orig_charspans_round_trip() {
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

    for graph_first in [false, true] {
        let (complete, _) = run_progressive(
            &mut client,
            AnalyzePipelineRequest {
                doc_id: format!("pipestream-round5-{graph_first}"),
                offsets: OffsetMode::Utf8 as i32,
                model: common::NAME.into(),
                steps: steps.clone(),
                typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: true }),
                pipestream_document: build_round5_doc(graph_first),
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
                doc_id: format!("pipestream-round5-{graph_first}"),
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
        for once in ["Grace Hopper", "KeyA", "KeyB", "ValA", "ValB", "ExtKey", "Corporate address", "Acme Corp", "CH"] {
            assert_eq!(src.matches(once).count(), 1, "graph_first={graph_first} once={once} src={src:?}");
        }

        let kv = imported.get::<KeyValuePairs>().unwrap();
        let mut pairs: Vec<(&str, &str)> =
            kv.pairs().iter().map(|p| (&src[p.key.range()], &src[p.value.range()])).collect();
        pairs.sort_unstable();
        let mut expected = vec![
            ("Country", "CH"),
            ("CustomerName", "Acme Corp"),
            ("Email", "ada@example.com"),
            ("ExtKey", "Ada"),
            ("FanKey", "FanVal1"),
            ("FanKey", "FanVal2"),
            ("KeyA", "ValA"),
            ("KeyB", "ValB"),
            ("Reviewer", "Grace Hopper"),
        ];
        expected.sort_unstable();
        assert_eq!(pairs, expected);

        let boxes = imported.get::<LayoutBoxes>().unwrap();
        let mut box_texts: Vec<&str> = boxes.iter().map(|b| &src[b.span.range()]).collect();
        box_texts.sort_unstable();
        assert_eq!(box_texts, vec!["Ada", "Ada", "ExtKey", "FanKey"]);
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn progressive_refuses_cross_graph_data_duplicate_unparented_claim() {
    let (server, mut client) = common::serve().await;

    let mut dup = Wire::default();
    dup.msg(5, |b| {
        b.str_val(1, "#/body").bytes_val(3, &ref_msg("#/key_value_items/0")).bytes_val(3, &ref_msg("#/form_items/0"));
    });
    push_text(
        &mut dup,
        TextSpec {
            tag: 6,
            self_ref: "#/texts/0",
            parent: None,
            lbl: 17,
            orig: "SharedUnparented",
            text: "SharedUnparented",
            prov: None,
            level: None,
        },
    );
    for (tag, self_ref) in [(10u32, "#/key_value_items/0"), (11u32, "#/form_items/0")] {
        dup.msg(tag, |kv| {
            kv.str_val(1, self_ref).bytes_val(2, &ref_msg("#/body")).msg(12, |g| {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, 0).bytes_val(6, &ref_msg("#/texts/0"));
                });
            });
        });
    }

    let err = client
        .analyze_document_progressive(AnalyzePipelineRequest { pipestream_document: dup.b, ..Default::default() })
        .await
        .expect_err("expected INVALID_ARGUMENT for cross-GraphData unparented duplicate claim");
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("#/form_items/0"));
    assert!(err.message().contains("#/texts/0"));
    assert_eq!(
        err.metadata().get("turbo-code").and_then(|v| v.to_str().ok()),
        Some(TURBO_E_INVALID_ARGUMENT.to_string().as_str())
    );
    assert_eq!(err.metadata().get("turbo-field").and_then(|v| v.to_str().ok()), Some("21"));
    server.stop().await;
}
