//! Documents for the per-view search quality tests (#2416): one planted
//! value, a PII rewrite view where it reads `[E]`, and noise, artifact and
//! text quality steps run on the source view, on the rewrite view, or on
//! both, each from its own view's sentences and tokens; or on no view at
//! all, for a projection that is asked to measure (#2427). Each test
//! binary uses its own subset.
#![allow(dead_code)]

use turbo_analysis::{Analyzer, Bound, Document, ViewId};
use turbo_kserve::offsets::OffsetMode;
use turbo_kserve::proto::result::{
    ProjectSearchDocumentRequest, SearchAssessmentState, SearchDocumentProjection, SearchQualityKind,
    SearchQualityMeasurement, SearchSpanQualityRow, SearchViewQuality,
};
use turbo_kserve::results::disclosure::{Disclosure, PiiOutputPolicy};
use turbo_kserve::results::document::codecs;
use turbo_kserve::results::search_projection::{
    SearchProjectionAsk, document_to_search_projection_asked, document_to_search_projection_bound,
    project_search_document_under, validate_search_projection,
};
use turbo_normalize::artifacts::ArtifactDetector;
use turbo_normalize::noise::NoiseScorer;
use turbo_normalize_layers::TextQualityAnnotator;
use turbo_pii::PiiDetector;
use turbo_pii::rewrite::{MASKED, MaskPolicy, MaskedView, REDACTED, RedactedView, RewritePolicy, StaticReplacer};
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::uax29::UntypedWordTokenizer;

pub const EMAIL: &str = "alice.planted@example.com";
/// Another address, of another length and letter mix.
pub const OTHER: &str = "QZXJ.KVWPQ.ZZZZ.XXXXXXXX.YYYYYYYY@EXAMPLE.ORG";
/// The redacted view, where each finding reads `[E]`.
pub const REWRITE: ViewId = ViewId(1);
/// The instance name of every layer measured on the redacted view.
pub const RW: &str = "rewritten";
/// The instance name of every layer measured on the masked view.
pub const MK: &str = "masked";
pub const REWRITTEN: Disclosure = Disclosure { rewritten_text: true, full_text: false, detail: false };

pub const UNASSESSED: i32 = SearchAssessmentState::Unassessed as i32;
pub const ASSESSED: i32 = SearchAssessmentState::Assessed as i32;
pub const FAILED: i32 = SearchAssessmentState::Failed as i32;
pub const WITHHELD: i32 = SearchAssessmentState::Withheld as i32;
pub const NOISE: i32 = SearchQualityKind::Noise as i32;
pub const ARTIFACTS: i32 = SearchQualityKind::Artifacts as i32;
pub const TEXT_QUALITY: i32 = SearchQualityKind::TextQuality as i32;
pub const SPAN_QUALITY: i32 = SearchQualityKind::SpanQuality as i32;

/// Which views a fixture's quality steps measure.
#[derive(Clone, Copy, PartialEq)]
pub enum Measure {
    /// The source view alone, as default instances.
    Source,
    /// The source view, and the redacted view as instances named [`RW`].
    Both,
    /// Both, and a masked view as instances named [`MK`].
    Three,
}

/// `text` analysed for PII, redacted, and measured as `measure` says:
/// for each measured view, the sentence, token and three quality steps
/// over that view, written as instances of that view's name.
pub fn analyzed_text(text: String, measure: Measure) -> Document {
    let mut builder = Analyzer::builder()
        .add(PiiDetector::cursor())
        .step(RedactedView::new(RewritePolicy::new(StaticReplacer::new("[E]"))).bound());
    let mut measured = vec![("", "")];
    if measure != Measure::Source {
        measured.push((REDACTED.name, RW));
    }
    if measure == Measure::Three {
        builder = builder.step(MaskedView::all(MaskPolicy::new('#').unwrap()).bound());
        measured.push((MASKED.name, MK));
    }
    for (view, name) in measured {
        builder = builder
            .step(Bound::new(RuleSentenceDetector::new("en")).read(0, view).write(0, name))
            .step(Bound::new(UntypedWordTokenizer::default()).read(0, view).read(1, name).write(0, name))
            .step(
                Bound::new(TextQualityAnnotator)
                    .read(0, view)
                    .read(1, name)
                    .read(2, name)
                    .write(0, name)
                    .write(1, name),
            )
            .step(Bound::new(NoiseScorer::new()).read(0, view).write(0, name))
            .step(Bound::new(ArtifactDetector::default()).read(0, view).write(0, name));
    }
    let mut docs = vec![Document::new(text)];
    for r in builder.build().unwrap().run(&mut docs) {
        r.unwrap();
    }
    docs.pop().unwrap()
}

pub fn analyzed(value: &str, measure: Measure) -> Document {
    analyzed_text(sentence(value), measure)
}

/// `text` with its findings and its redacted view, and a masked view when
/// `masked`. No step splits or measures any view: what most pipelines
/// hand a projection.
pub fn unmeasured_text(text: String, masked: bool) -> Document {
    let mut builder = Analyzer::builder()
        .add(PiiDetector::cursor())
        .step(RedactedView::new(RewritePolicy::new(StaticReplacer::new("[E]"))).bound());
    if masked {
        builder = builder.step(MaskedView::all(MaskPolicy::new('#').unwrap()).bound());
    }
    let mut docs = vec![Document::new(text)];
    for r in builder.build().unwrap().run(&mut docs) {
        r.unwrap();
    }
    docs.pop().unwrap()
}

/// The text of [`analyzed`], as [`unmeasured_text`].
pub fn unmeasured(value: &str) -> Document {
    unmeasured_text(sentence(value), false)
}

/// "Write to <value> today. Then call the office.", with a mojibake word
/// so the noise and artifact steps have something to find.
pub fn sentence(value: &str) -> String {
    format!("Write to {value} today. Then call the caf\u{c3}\u{a9} office.")
}

/// The projection on `view` that is asked to measure the source view and
/// `view` (`measure_quality`).
pub fn asked_on(doc: &Document, view: ViewId, disclosure: &Disclosure) -> SearchDocumentProjection {
    let ask = SearchProjectionAsk {
        target_view: view,
        offsets: OffsetMode::Utf8,
        binding: None,
        analyzer_config_digest: &[],
        disclosure,
        measure_quality: true,
        quality_language: "",
    };
    let p = document_to_search_projection_asked("d", doc, &ask).unwrap();
    validate_search_projection(&p).unwrap();
    p
}

/// [`asked_on`] the redacted view.
pub fn asked(doc: &Document, disclosure: &Disclosure) -> SearchDocumentProjection {
    asked_on(doc, REWRITE, disclosure)
}

/// The request for the redacted view of `doc` under `rewritten_text`.
pub fn request(doc: &Document, measure_quality: bool) -> ProjectSearchDocumentRequest {
    ProjectSearchDocumentRequest {
        doc_id: "d".into(),
        graph: turbo_analysis::export::export(doc, codecs()).unwrap().to_bytes().unwrap(),
        view: u32::from(REWRITE.0),
        pii_output: Some(REWRITTEN.to_options()),
        measure_quality,
        ..Default::default()
    }
}

/// The server policy that lets a rewrite view's text leave and no more.
pub const REWRITE_ONLY: PiiOutputPolicy = PiiOutputPolicy { full_text: false, detail: false, ..PiiOutputPolicy::ALL };

/// [`asked`] through the request handler, with the server's policy capped
/// at `rewritten_text`.
pub fn handled_asking(doc: &Document) -> SearchDocumentProjection {
    project_search_document_under(&request(doc, true), REWRITE_ONLY).unwrap()
}

pub fn projected_on(doc: &Document, view: ViewId, disclosure: &Disclosure) -> SearchDocumentProjection {
    let p = document_to_search_projection_bound("d", doc, view, OffsetMode::Utf8, None, &[], disclosure).unwrap();
    validate_search_projection(&p).unwrap();
    p
}

pub fn projected(doc: &Document, disclosure: &Disclosure) -> SearchDocumentProjection {
    projected_on(doc, REWRITE, disclosure)
}

/// The same projection through the request handler, with the server's
/// policy capped at `rewritten_text`: asking for both views grants no more.
pub fn handled(doc: &Document) -> SearchDocumentProjection {
    project_search_document_under(&request(doc, false), REWRITE_ONLY).unwrap()
}

pub fn views(p: &SearchDocumentProjection) -> &[SearchViewQuality] {
    &p.quality.as_ref().unwrap().views
}

/// The summary of view `id`.
pub fn view(p: &SearchDocumentProjection, id: u32) -> &SearchViewQuality {
    views(p).iter().find(|v| v.view_id == id).unwrap_or_else(|| panic!("no quality summary of view {id}"))
}

/// The one measurement of `kind` on view `id`.
pub fn one(p: &SearchDocumentProjection, id: u32, kind: i32) -> &SearchQualityMeasurement {
    let of_kind: Vec<_> = view(p, id).measurements.iter().filter(|m| m.kind == kind).collect();
    assert_eq!(of_kind.len(), 1, "view {id} kind {kind}: {of_kind:?}");
    of_kind[0]
}

/// The layer instance a measurement names; `None` for one that names none.
pub fn instance(m: &SearchQualityMeasurement) -> Option<&str> {
    m.provenance.as_ref().map(|p| p.instance.as_str())
}

/// The four kinds every view summary holds, in wire order.
pub const KINDS: [i32; 4] = [NOISE, ARTIFACTS, TEXT_QUALITY, SPAN_QUALITY];

/// The span quality rows of view `id`.
pub fn span_rows(p: &SearchDocumentProjection, id: u32) -> &[SearchSpanQualityRow] {
    &one(p, id, SPAN_QUALITY).spans
}

/// A view summary with its offset-dependent fields (`text_len` and `SPAN_QUALITY`
/// wire offsets) normalized to zero so whole-view figures can be compared
/// directly across `OffsetMode`s.
pub fn whole_view_summary(v: &SearchViewQuality) -> SearchViewQuality {
    let mut c = v.clone();
    c.text_len = 0;
    for m in &mut c.measurements {
        for r in &mut m.spans {
            r.span_start = 0;
            r.span_end = 0;
        }
    }
    c
}

/// The three figures of view `id`: (noise score, noise chars), artifact
/// count, text quality metrics.
pub fn figures(p: &SearchDocumentProjection, id: u32) -> ((Option<f64>, Option<i64>), Option<i64>, String) {
    let n = one(p, id, NOISE);
    (
        (n.worst_noise_score, n.union_noise_chars),
        one(p, id, ARTIFACTS).artifact_count,
        format!("{:?}", one(p, id, TEXT_QUALITY).metrics),
    )
}

/// The (state, instance) of each kind on view `id`.
pub fn states(p: &SearchDocumentProjection, id: u32) -> Vec<(i32, Option<&str>)> {
    KINDS.iter().map(|&kind| one(p, id, kind)).map(|m| (m.state, instance(m))).collect()
}

/// `state` and instance `name` for each of the three kinds, as [`states`] gives them.
pub fn all(state: i32, name: Option<&'static str>) -> Vec<(i32, Option<&'static str>)> {
    vec![(state, name); KINDS.len()]
}
