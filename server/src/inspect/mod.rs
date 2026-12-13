//! Document inspection and chunk projection RPC handlers
//! (`InspectDocumentWindow` and `ProjectChunks`, issue #1220).

// The light build reaches only part of this module (lib.rs).
#![cfg_attr(not(feature = "full"), allow(dead_code, unused_imports))]

mod bindings;
#[cfg(feature = "full")]
pub mod heatmap;
pub mod pairwise;
pub mod pca;
pub mod project;
pub(crate) mod query;
#[cfg(test)]
mod scale;
pub mod stacks;
mod strategy;
#[cfg(feature = "full")]
pub mod window;
#[cfg(feature = "full")]
pub mod xray;

pub use project::project_chunks;

use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Span, ViewId};

use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::offsets::{OffsetMode, Offsetter};
use crate::proto::result::{DocumentShapeSummaryProto, DocumentWindowRequest, DocumentWindowResponse};
use crate::results::disclosure::{Disclosure, PiiOutputPolicy};
#[cfg(feature = "full")]
use crate::results::document::{codecs, layer_info, view_info};
use crate::results::{MAX_GRAPH_BYTES, over};

#[cfg(feature = "full")]
use heatmap::build_heatmap_lanes;
#[cfg(feature = "full")]
use window::{combined_segments, compute_window, document_chips};
#[cfg(feature = "full")]
use xray::{compute_xray, resolve_views};

fn bad(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, 0, message)
}

/// Executes `InspectDocumentWindow` on a binary [`DocumentGraph`], returning
/// the shape summary, paginated viewport window, sweep-line combined
/// elementary segments, document-level chips, multi-lane heatmaps, and
/// optional [`NormalizationXrayProto`] in the requested [`OffsetMode`],
/// under [`PiiOutputPolicy::ALL`].
#[cfg(feature = "full")]
pub fn inspect_document_window(req: &DocumentWindowRequest) -> Result<DocumentWindowResponse, Failure> {
    inspect_document_window_under(req, PiiOutputPolicy::ALL)
}

/// [`inspect_document_window`] under the server's `policy`: a window of a
/// document holding PII carries view text, so it needs that text disclosed
/// for `view` and any x-ray target (#1904).
#[cfg(feature = "full")]
pub fn inspect_document_window_under(
    req: &DocumentWindowRequest,
    policy: PiiOutputPolicy,
) -> Result<DocumentWindowResponse, Failure> {
    let disclosure = Disclosure::decide(req.pii_output.as_ref(), policy)?;
    if req.graph.len() as u64 > MAX_GRAPH_BYTES {
        return Err(over("max_graph_bytes", "document graph bytes", req.graph.len() as u64));
    }
    if req.graph.is_empty() {
        return Err(bad("graph: document graph bytes are required"));
    }
    let offset_mode = OffsetMode::from_proto(req.offsets)?;
    if req.heatmap_buckets > heatmap::MAX_HEATMAP_BUCKETS {
        return Err(over("max_heatmap_buckets", "heatmap_buckets", req.heatmap_buckets as u64));
    }

    let graph = DocumentGraph::from_bytes(&req.graph).map_err(|e| bad(format!("document graph: {e}")))?;
    let doc = import(&graph, codecs()).map_err(|e| bad(format!("document graph import: {e}")))?;

    let complete_views = resolve_views(&graph)?;
    let view_count = complete_views.len() as u32;
    if req.view >= view_count {
        return Err(bad(format!("view {} is out of range for document with {view_count} view(s)", req.view)));
    }
    let view_id = ViewId(req.view as u16);
    // An out-of-range target is the caller's mistake, said as for `view`,
    // before any disclosure check.
    if let Some(target) = req.xray_target_view
        && target >= view_count
    {
        return Err(bad(format!("xray_target_view {target} is out of range for document with {view_count} view(s)")));
    }
    disclosure.require_view_text(&doc, view_id, "inspect_document_window")?;
    if let Some(target) = req.xray_target_view {
        disclosure.require_view_text(&doc, ViewId(target as u16), "inspect_document_window xray")?;
    }
    let text = doc.text(view_id);
    let offsetter = Offsetter::new(text, offset_mode);

    let full_span = Span::new(0, text.len() as u32);
    let (_, total_units) = offsetter.to_wire(text, full_span);

    let summary = DocumentShapeSummaryProto {
        view: req.view,
        total_bytes: text.len() as u32,
        total_units,
        view_count: graph.views.len() as u32,
        layer_count: graph.layers.len() as u32,
        layers: graph.layers.iter().map(|r| layer_info(&graph, r)).collect(),
        views: graph.views.iter().map(|r| view_info(&graph, r)).collect(),
    };

    let (window_proto, window_span) = compute_window(text, req.view, &offsetter, req.page_size, req.page)?;
    let filter = window::LayerFilter { layers: &req.filter_layers, instances: &req.filter_layer_instances };
    let segments = combined_segments(&doc, view_id, text, window_span, &offsetter, filter)?;
    let chips = document_chips(&doc);
    let heatmap_lanes = build_heatmap_lanes(&doc, view_id, text, &offsetter, req.heatmap_buckets)?;
    let xray = match req.xray_target_view {
        Some(target_view) => Some(compute_xray(&graph, req.view, target_view, offset_mode)?),
        None => None,
    };

    Ok(DocumentWindowResponse {
        summary: Some(summary),
        window: Some(window_proto),
        segments,
        document_chips: chips,
        heatmap_lanes,
        xray,
    })
}
