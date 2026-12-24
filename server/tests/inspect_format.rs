//! End-to-end gRPC integration tests for `InspectDocumentWindow`,
//! `ProjectChunks`, `ListOutputFormats`, and `FormatDocument` on
//! `AnalysisService` (issue #1220).

#![cfg(feature = "full")]

#[path = "inspect_format/fixture.rs"]
mod fixture;

use fixture::{build_rich_graph_bytes, check_turbo_error, test_model_config};
use tonic::Code;
use turbo_kserve::api::{TURBO_E_CAPACITY, TURBO_E_INVALID_ARGUMENT};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{
    BudgetSpec, DocumentWindowRequest, FormatDocumentRequest, ListOutputFormatsRequest, OffsetMode, PiiOutputOptions,
    ProjectChunksRequest, XrayEditKindProto,
};
use turbo_kserve::results::MAX_WINDOWS;
use turbo_kserve::{Serve, Server};

#[tokio::test]
async fn inspect_project_and_format_rpcs_end_to_end() {
    let srv = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![test_model_config()],
        8 * 1024 * 1024,
        Serve { admin: false, ..Serve::default() },
    )
    .await
    .expect("start server");
    let addr = srv.local_addr();
    let endpoint = format!("http://{addr}");
    let mut client = AnalysisServiceClient::connect(endpoint).await.expect("connect AnalysisServiceClient");

    let (_doc, graph_bytes) = build_rich_graph_bytes();

    // 1. InspectDocumentWindow across UTF-8, UTF-16, and CodePoint OffsetModes,
    //    with NormalizationXray against View 1 and both exact and binned heatmaps.
    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let resp = client
            .inspect_document_window(DocumentWindowRequest {
                graph: graph_bytes.clone(),
                view: 0,
                offsets: mode as i32,
                page_size: 16_000,
                page: 0,
                filter_layers: Vec::new(),
                filter_layer_instances: Vec::new(),
                heatmap_buckets: 0,
                xray_target_view: Some(1),
                pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }),
            })
            .await
            .expect("InspectDocumentWindow succeeds")
            .into_inner();

        let summary = resp.summary.expect("summary present");
        assert_eq!(summary.view, 0);
        assert_eq!(summary.total_bytes, 88);
        assert_eq!(summary.view_count, 2);
        assert!(!summary.layers.is_empty());
        // "Café 😀" saves 3 bytes in UTF-16 (5+4=9 bytes vs 4+2=6 UTF-16 units -> 88 - 3 = 85)
        // and 4 bytes in CodePoint (5+4=9 bytes vs 4+1=5 code points -> 88 - 4 = 84).
        match mode {
            OffsetMode::Utf8 => assert_eq!(summary.total_units, 88),
            OffsetMode::Utf16 => assert_eq!(summary.total_units, 85),
            OffsetMode::CodePoint => assert_eq!(summary.total_units, 84),
        }

        let win = resp.window.expect("window present");
        assert_eq!(win.page, 0);
        assert_eq!(win.page_count, 1);
        assert_eq!(win.start, 0);
        assert_eq!(win.end, summary.total_units);

        // Verify discontinuous entity ("Café" 0..5 and "Paris" 40..45) is NOT active in the gap ("contact" 11..18).
        assert!(!resp.segments.is_empty());
        let contact_seg = resp.segments.iter().find(|s| s.text == "contact").expect("elementary segment for 'contact'");
        assert!(
            !contact_seg.annotations.iter().any(|a| a.layer == "turbo:entities" && a.label == "MISC"),
            "discontinuous entity gap must not carry the MISC entity annotation"
        );
        let paris_seg = resp.segments.iter().find(|s| s.text == "Paris").expect("elementary segment for 'Paris'");
        assert!(paris_seg.annotations.iter().any(|a| a.layer == "turbo:entities" && a.label == "LOC"));
        assert!(paris_seg.annotations.iter().any(|a| a.layer == "turbo:entities" && a.label == "MISC"));

        // Verify document chips and heatmap lanes.
        assert!(resp.document_chips.iter().any(|c| c.layer == "turbo:categories" && c.label == "positive"));
        assert!(resp.document_chips.iter().any(|c| c.layer == "turbo:language" && c.label == "eng"));
        assert!(resp.heatmap_lanes.iter().any(|l| l.id == "tokens"));
        assert!(resp.heatmap_lanes.iter().any(|l| l.id == "entities"));
        assert!(resp.heatmap_lanes.iter().any(|l| l.id == "pii"));
        assert!(resp.heatmap_lanes.iter().any(|l| l.id == "sentiment"));
        assert!(resp.heatmap_lanes.iter().any(|l| l.id == "chunks"));

        // Verify NormalizationXray diff runs from View 0 to View 1.
        let xray = resp.xray.expect("xray present");
        assert_eq!(xray.from_view, 0);
        assert_eq!(xray.to_view, 1);
        assert_eq!(xray.steps.len(), 1);
        assert_eq!(xray.steps[0].instance, "normalized");
        assert!(xray.runs.iter().any(|r| r.kind == XrayEditKindProto::Inserted as i32 && r.child_text == "[NORM] "));
        assert!(
            xray.runs
                .iter()
                .any(|r| r.kind == XrayEditKindProto::Replaced as i32 && r.parent_text == "é" && r.child_text == "e")
        );
        for r in &xray.runs {
            if r.kind == XrayEditKindProto::Equal as i32 {
                assert_eq!(r.parent_text, r.child_text, "Equal xray run texts must match byte for byte");
            }
        }
    }

    // Check binned heatmap mode (heatmap_buckets = 4) and filter_layers.
    let binned = client
        .inspect_document_window(DocumentWindowRequest {
            graph: graph_bytes.clone(),
            view: 0,
            offsets: OffsetMode::Utf8 as i32,
            page_size: 32,
            page: 1,
            filter_layers: vec!["turbo:pii".into()],
            filter_layer_instances: Vec::new(),
            heatmap_buckets: 4,
            xray_target_view: None,
            pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }),
        })
        .await
        .expect("binned InspectDocumentWindow succeeds")
        .into_inner();
    assert_eq!(binned.window.as_ref().unwrap().page, 1);
    assert_eq!(binned.window.as_ref().unwrap().page_count, 3);
    for seg in &binned.segments {
        for ann in &seg.annotations {
            assert_eq!(ann.layer, "turbo:pii");
        }
    }
    for lane in &binned.heatmap_lanes {
        assert_eq!(lane.buckets.len(), 4);
    }

    // Verify structured refusals on InspectDocumentWindow.
    let bad_view = client
        .inspect_document_window(DocumentWindowRequest {
            graph: graph_bytes.clone(),
            view: 99,
            offsets: OffsetMode::Utf8 as i32,
            page_size: 16_000,
            ..Default::default()
        })
        .await
        .unwrap_err();
    check_turbo_error(&bad_view, Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT);

    let over_buckets = client
        .inspect_document_window(DocumentWindowRequest {
            graph: graph_bytes.clone(),
            view: 0,
            offsets: OffsetMode::Utf8 as i32,
            page_size: 16_000,
            heatmap_buckets: (MAX_WINDOWS as u32) + 1,
            pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }),
            ..Default::default()
        })
        .await
        .unwrap_err();
    check_turbo_error(&over_buckets, Code::OutOfRange, TURBO_E_CAPACITY);

    // 2. ProjectChunks in 2D and 3D with drift curve, term stacks, and strategy matrix.
    for pca_dims in [2u32, 3u32] {
        let proj_resp = client
            .project_chunks(ProjectChunksRequest {
                graph: graph_bytes.clone(),
                offsets: OffsetMode::Utf16 as i32,
                pca_dims,
                max_stack_segments: 3,
                include_drift_curve: true,
                include_strategy_matrix: true,
                strategy_budgets: vec![
                    BudgetSpec {
                        name: "single".into(),
                        max_tokens: 32,
                        target_tokens: 16,
                        size_weight: 1000,
                        overhead: 1,
                        fill_and_cut: false,
                    },
                    BudgetSpec {
                        name: "split".into(),
                        max_tokens: 8,
                        target_tokens: 5,
                        size_weight: 1000,
                        overhead: 1,
                        fill_and_cut: false,
                    },
                ],
                pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }),
                ..Default::default()
            })
            .await
            .expect("ProjectChunks succeeds")
            .into_inner();

        let proj = proj_resp.projection.expect("projection present");
        assert_eq!(proj.pca_dims, pca_dims);
        assert_eq!(proj.explained_variance.len(), pca_dims as usize);
        assert_eq!(proj.points.len(), 2);
        assert!(proj.points[0].adjacent_cosine.is_some());
        assert!(proj.points[1].adjacent_cosine.is_none());
        // With 2 distinct points, the 1st principal component captures 100% of variance.
        assert!((proj.explained_variance[0] - 1.0).abs() < 1e-5);

        let drift = proj_resp.drift_curve.expect("drift_curve present");
        assert_eq!(drift.gaps.len(), 2);
        assert!(drift.gaps[0].is_chunk_cut);

        assert_eq!(proj_resp.chunk_term_stacks.len(), 2);
        for stack in &proj_resp.chunk_term_stacks {
            assert!(stack.segments.len() <= 3);
            let kept_share: f32 = stack.segments.iter().map(|s| s.share).sum();
            let other_share = if stack.total_weight > 0.0 { stack.other_weight / stack.total_weight } else { 0.0 };
            assert!((kept_share + other_share - 1.0).abs() < 1e-5);
        }
        let doc_stack = proj_resp.document_term_stack.expect("document_term_stack present");
        assert!(doc_stack.total_terms >= 10);

        let matrix = proj_resp.strategy_matrix.expect("strategy_matrix present");
        assert_eq!(matrix.strategies.len(), 2);
        assert_eq!(matrix.strategies[0].name, "single");
        assert_eq!(matrix.strategies[0].chunk_count, 1);
        assert_eq!(matrix.strategies[1].name, "split");
        assert_eq!(matrix.strategies[1].chunk_count, 2);
        assert_eq!(matrix.strategies[1].disagreements_with_baseline, 0);
    }

    // 3. ListOutputFormats and FormatDocument across all 9 formats.
    let formats_resp =
        client.list_output_formats(ListOutputFormatsRequest {}).await.expect("ListOutputFormats").into_inner();
    let format_ids: Vec<&str> = formats_resp.formats.iter().map(|f| f.format_id.as_str()).collect();
    assert_eq!(
        format_ids,
        vec!["brat", "concepts-csv", "concepts-jsonl", "conllu", "csv", "jsonld", "markdown", "tsv", "warc"]
    );

    for fmt_id in format_ids {
        let exported = client
            .format_document(FormatDocumentRequest {
                doc_id: "doc-1220".into(),
                graph: graph_bytes.clone(),
                format_id: fmt_id.into(),
                offsets: OffsetMode::Utf16 as i32,
                pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }), // PII text (#1904)
            })
            .await
            .unwrap_or_else(|e| panic!("FormatDocument({fmt_id}) failed: {e:?}"))
            .into_inner();
        assert_eq!(exported.format_id, fmt_id);
        assert!(!exported.media_type.is_empty());
        assert!(!exported.file_extension.is_empty());
        assert!(!exported.content.is_empty(), "{fmt_id} content must be non-empty");
    }

    drop(client);
    srv.stop().await;
}
