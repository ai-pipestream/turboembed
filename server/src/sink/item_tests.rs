//! A sink item for a document whose graph may not leave (#2403): with a
//! typed projection and a search projection configured, the item still
//! carries no digest of the source text or of the graph, on either way an
//! item is made (from the document, or from graph bytes).

use prost::Message;
use turbo_analysis::export::graph_content_digest;
use turbo_analysis::{Analyzer, Document, ViewId, ViewTextDigest};
use turbo_pii::PiiDetector;
use turbo_pii::rewrite::MaskedView;

use super::document::{SinkSearch, SinkTyped, exported_item, graph_item};
use crate::proto::result::OffsetMode;
use crate::proto::sink::DocumentSinkItem;
use crate::results::disclosure::Disclosure;
use crate::results::document::{codecs, export_document_response};

const EMAIL: &str = "alice.planted@example.com";
const REWRITTEN: Disclosure = Disclosure { rewritten_text: true, full_text: false, detail: false };
/// Both projections on the masked view.
const ON_MASKED: Option<SinkTyped> = Some(SinkTyped { view: 1, offsets: OffsetMode::Utf8 });
const SEARCH_ON_MASKED: SinkSearch = SinkSearch {
    on: SinkTyped { view: 1, offsets: OffsetMode::Utf8 },
    measure_quality: false,
    quality_language: String::new(),
};

/// A document that is only the address, with its findings and masked view.
fn masked() -> Document {
    let analyzer =
        Analyzer::builder().add(PiiDetector::cursor()).step(MaskedView::by_kind('*').unwrap().bound()).build().unwrap();
    let mut docs = vec![Document::new(EMAIL.to_owned())];
    for r in analyzer.run(&mut docs) {
        r.unwrap();
    }
    docs.pop().unwrap()
}

fn graph_bytes(doc: &Document) -> Vec<u8> {
    turbo_analysis::export::export(doc, codecs()).unwrap().to_bytes().unwrap()
}

/// The item made from the document, and the one made from its graph bytes.
fn items(doc: &Document, disclosure: &Disclosure) -> [(&'static str, DocumentSinkItem); 2] {
    let exported = export_document_response(doc, &Disclosure::FULL).unwrap();
    let from_doc = exported_item("d", exported, doc, ON_MASKED, Some(&SEARCH_ON_MASKED), disclosure, None).unwrap();
    let from_graph = graph_item("d", graph_bytes(doc), ON_MASKED, Some(&SEARCH_ON_MASKED), disclosure, None).unwrap();
    [("from the document", from_doc), ("from graph bytes", from_graph)]
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn holds(item: &DocumentSinkItem, needle: &[u8]) -> bool {
    item.encode_to_vec().windows(needle.len()).any(|w| w == needle)
}

#[test]
fn an_item_with_its_graph_withheld_carries_no_digest_of_the_source() {
    let doc = masked();
    let text = ViewTextDigest::of_text(doc.text(ViewId::SOURCE)).as_bytes().to_vec();
    let graph = graph_content_digest(&graph_bytes(&doc)).as_bytes().to_vec();
    for disclosure in [REWRITTEN, Disclosure::FINDINGS] {
        for (path, item) in items(&doc, &disclosure) {
            assert!(item.graph.is_empty(), "{path}: the graph is withheld");
            assert!(item.typed.is_some(), "{path}: the typed projection is carried");
            assert_eq!(item.search_projection.is_some(), disclosure.rewritten_text, "{path}");
            for (what, digest) in [("source text", &text), ("graph bytes", &graph)] {
                assert!(!holds(&item, digest), "{path}, {disclosure:?}: the item carries the SHA-256 of the {what}");
                assert!(!holds(&item, hex(digest).as_bytes()), "{path}, {disclosure:?}: hex SHA-256 of the {what}");
            }
            assert!(!holds(&item, EMAIL.as_bytes()), "{path}: the value itself left");
        }
    }
}

/// With the full text allowed the same item names its source by digest.
#[test]
fn an_item_that_carries_its_graph_keeps_the_digests() {
    let doc = masked();
    let text = ViewTextDigest::of_text(doc.text(ViewId::SOURCE)).as_bytes().to_vec();
    for (path, item) in items(&doc, &Disclosure::FULL) {
        assert!(!item.graph.is_empty(), "{path}");
        assert!(holds(&item, &text), "{path}: the source text digest is carried");
    }
}

/// With `--sink-search-quality` an item made from the document carries
/// the projection a direct call that is asked to measure gives, and one
/// made from graph bytes the projection the request handler gives
/// (#2416): the rewrite measured from its own text, and the original
/// only when the source text may leave.
#[test]
fn both_ways_of_making_an_item_measure_as_a_call_that_asks_does() {
    use crate::proto::result::{ProjectSearchDocumentRequest, SearchAssessmentState as State, SearchQualityKind};
    use crate::results::search_projection::{
        SearchProjectionAsk, document_to_search_projection_asked, measure, project_search_document,
    };

    let doc = masked();
    let search = SinkSearch { measure_quality: true, ..SEARCH_ON_MASKED };
    for disclosure in [REWRITTEN, Disclosure::FULL] {
        let ask = SearchProjectionAsk {
            target_view: ViewId(1),
            offsets: crate::offsets::OffsetMode::Utf8,
            binding: None,
            analyzer_config_digest: &[],
            disclosure: &disclosure,
            measure_quality: true,
            quality_language: "",
        };
        let direct = document_to_search_projection_asked("d", &doc, &ask).unwrap();
        let handled = project_search_document(&ProjectSearchDocumentRequest {
            doc_id: "d".into(),
            graph: graph_bytes(&doc),
            view: 1,
            pii_output: Some(disclosure.to_options()),
            measure_quality: true,
            ..Default::default()
        })
        .unwrap();
        let exported = export_document_response(&doc, &Disclosure::FULL).unwrap();
        let from_doc = exported_item("d", exported, &doc, None, Some(&search), &disclosure, None).unwrap();
        let from_graph = graph_item("d", graph_bytes(&doc), None, Some(&search), &disclosure, None).unwrap();
        for (path, item, call) in [("from the document", from_doc, direct), ("from graph bytes", from_graph, handled)] {
            assert_eq!(item.search_projection.as_ref(), Some(&call), "{path}, {disclosure:?}");
            let noise = |view: u32| {
                let of_view = call.quality.as_ref().unwrap().views.iter().find(|v| v.view_id == view).unwrap();
                of_view.measurements.iter().find(|m| m.kind == SearchQualityKind::Noise as i32).cloned().unwrap()
            };
            assert_eq!(noise(1).state, State::Assessed as i32, "{path}, {disclosure:?}");
            assert_eq!(noise(1).provenance.unwrap().instance, measure::REWRITTEN, "{path}");
            let original = if disclosure.full_text { State::Assessed } else { State::Unassessed };
            assert_eq!(noise(0).state, original as i32, "{path}, {disclosure:?}");
            assert_eq!(holds(&item, EMAIL.as_bytes()), disclosure.full_text, "{path}, {disclosure:?}");
            // What was measured for the projection is in no graph.
            assert!(item.layers.iter().all(|l| l.instance != measure::REWRITTEN), "{path}");
        }
    }
}
