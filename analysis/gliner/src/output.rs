use crate::{
    BatchRunTelemetry, Candidate, ExtractionSchema, Model, OpenSpanModel, PackedInput,
    runs::{BatchDriver, run_batch},
    schema::MAX_TOKENS,
    window::{Refusal, Window},
};
use std::path::Path;
use std::sync::Arc;
use turbo_analysis::{
    Anchor, Annotator, Document, Error, Evidence, EvidenceStep, Execution, Fnv1a, IxRange, Key, Layer, ModelRef, Refs,
    Span, Spans, Support, Tag, TagConcept, TagSet, View,
};
use turbo_analysis_embed::{EncoderOptions, RunFailure};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_zoo::{Acceptances, UserId, Zoo};

/// Checkpoint logits and decision threshold aligned to emitted entities.
/// Evidence support points here so thresholds are not mistaken for calibrated scores.
pub struct Decisions {
    pub logits: Vec<f32>,
    pub threshold: f32,
}
impl Layer for Decisions {
    const ID: &'static str = "turbo:gliner-decisions";
    fn anchor() -> Anchor {
        Anchor::aligned::<Entities>()
    }
    fn len(&self) -> usize {
        self.logits.len()
    }
    fn content_hash(&self) -> Option<u64> {
        let mut h = Fnv1a::new();
        h.u32(self.threshold.to_bits());
        for logit in &self.logits {
            h.u32(logit.to_bits());
        }
        Some(h.finish())
    }
    fn check(&self) -> Result<(), String> {
        if !self.threshold.is_finite()
            || !(0.0..=1.0).contains(&self.threshold)
            || self.logits.iter().any(|x| !x.is_finite())
        {
            return Err("gliner decisions require finite logits and threshold in [0,1]".into());
        }
        Ok(())
    }
}

enum Engine {
    Deberta(Arc<Model>),
    OpenSpan { model: Arc<OpenSpanModel>, label_states: Vec<f32> },
}

pub struct GlinerAnnotator {
    engine: Engine,
    schema: ExtractionSchema,
    kinds: Arc<TagSet>,
}
impl GlinerAnnotator {
    pub fn new(model: Arc<Model>, schema: ExtractionSchema) -> Self {
        let kinds = schema_kinds(&schema);
        Self { engine: Engine::Deberta(model), schema, kinds }
    }

    /// Creates an annotator over a loaded [`OpenSpanModel`] (`HEAD_OPEN_SPAN`),
    /// pre-encoding and normalizing the label embeddings in `schema`.
    pub fn from_open_span(model: Arc<OpenSpanModel>, schema: ExtractionSchema) -> Result<Self, String> {
        if schema.verify_english_mentions {
            return Err("English mention verification requires a GLiNER DeBERTa checkpoint".into());
        }
        let label_states = model.embed_labels(schema.prompts())?;
        let kinds = schema_kinds(&schema);
        Ok(Self { engine: Engine::OpenSpan { model, label_states }, schema, kinds })
    }

    /// Opens a `HEAD_OPEN_SPAN` bundle at `dir` and prepares an annotator for `schema`.
    pub fn open_bundle(
        dir: &Path,
        name: Option<&str>,
        options: &EncoderOptions,
        schema: ExtractionSchema,
    ) -> Result<Self, String> {
        let model = Arc::new(OpenSpanModel::open(dir, name, options)?);
        Self::from_open_span(model, schema)
    }

    /// Fetches a `HEAD_OPEN_SPAN` bundle `id` from `zoo` and prepares an annotator for `schema`.
    pub fn from_zoo(
        zoo: &Zoo<'_>,
        id: &str,
        name: Option<&str>,
        options: &EncoderOptions,
        schema: ExtractionSchema,
        user: &UserId,
        acceptances: &Acceptances,
    ) -> Result<Self, String> {
        let model = Arc::new(OpenSpanModel::from_zoo(zoo, id, name, options, user, acceptances)?);
        Self::from_open_span(model, schema)
    }

    /// Finds the first redistributable `HEAD_OPEN_SPAN`
    /// [`Component::EntityExtractor`](turbo_zoo::Component::EntityExtractor) for
    /// `language` in `zoo`, fetches it, and prepares an annotator for `schema`.
    pub fn from_zoo_language(
        zoo: &Zoo<'_>,
        language: &str,
        name: Option<&str>,
        options: &EncoderOptions,
        schema: ExtractionSchema,
        user: &UserId,
        acceptances: &Acceptances,
    ) -> Result<Self, String> {
        let model = Arc::new(OpenSpanModel::from_zoo_language(zoo, language, name, options, user, acceptances)?);
        Self::from_open_span(model, schema)
    }

    /// Build evidence after this annotator's two outputs are added to a Document.
    /// Both default and named instances are supported. Thresholds live in the
    /// aligned Decisions layer and are linked by evidence support ranges.
    pub fn evidence(
        doc: &Document,
        entities: Key<Entities>,
        decisions: Key<Decisions>,
    ) -> Result<Evidence<Entities>, Error> {
        let fail = |s: &str| Error::Annotator { annotator: Self::ID, detail: s.into() };
        let d = doc.require(&decisions)?;
        if !doc.made_on(decisions.id()).contains(&entities.id()) {
            return Err(fail("gliner decision/entity instance mismatch"));
        }
        let mut ev = EvidenceStep::new(entities).build(doc)?;
        let index = ev.layers.len() as u32;
        Arc::make_mut(&mut ev.layers).push(turbo_analysis::export::LayerRef {
            layer: Decisions::ID.into(),
            instance: decisions.name.to_owned(),
        });
        let mut supports = Vec::new();
        let mut rows = vec![0];
        for i in 0..d.logits.len() {
            let (a, b) = if ev.support_row.is_empty() {
                (i, i + 1)
            } else {
                (ev.support_row[i] as usize, ev.support_row[i + 1] as usize)
            };
            supports.extend_from_slice(&ev.support[a..b]);
            supports.push(Support { layer: index, start: i as u32, end: i as u32 + 1 });
            rows.push(supports.len() as u32);
        }
        ev.support = supports;
        ev.support_row = rows;
        ev.raw = d.logits.iter().enumerate().map(|(i, &x)| (i as u32, f64::from(x))).collect();
        Ok(ev)
    }

    /// Multi-document batch run failures recorded before per-document retry,
    /// counted over the model's whole life (shared by every annotator on the
    /// same [`Model`]). An open-span engine runs no cross-document batches,
    /// so it always reports the default.
    pub fn batch_run_telemetry(&self) -> BatchRunTelemetry {
        match &self.engine {
            Engine::Deberta(model) => model.batch_run_telemetry(),
            Engine::OpenSpan { .. } => BatchRunTelemetry::default(),
        }
    }
}
impl Annotator for GlinerAnnotator {
    const ID: &'static str = "turbo:gliner";
    const VERSION: &'static str = "3";
    type Reads = (View, Tokens, Option<Sentences>);
    type Writes = (Entities, Decisions);
    fn model(&self) -> Option<ModelRef> {
        match &self.engine {
            Engine::Deberta(m) => Some(m.identity().clone()),
            Engine::OpenSpan { model, .. } => Some(model.identity().clone()),
        }
    }
    fn execution(&self) -> Option<Execution> {
        match &self.engine {
            Engine::Deberta(m) => m.execution().cloned(),
            Engine::OpenSpan { model, .. } => Some(model.execution().clone()),
        }
    }
    fn config_hash(&self) -> u64 {
        let (config, identity) = match &self.engine {
            Engine::Deberta(m) => (serde_json::to_vec(m.config()).expect("finite validated config"), m.identity()),
            Engine::OpenSpan { model, .. } => (model.config_bytes().to_vec(), model.identity()),
        };
        let centered = self.schema.token_windows
            && matches!(&self.engine, Engine::Deberta(m) if m.window_policy != crate::hailo_projection::WindowPolicy::Direct);
        let confirm = self.schema.token_windows
            && matches!(&self.engine, Engine::Deberta(m) if m.window_policy == crate::hailo_projection::WindowPolicy::ConfirmTies);
        let base_hash = config_hash(
            &config,
            self.schema.labels(),
            self.schema.prompts(),
            self.schema.threshold(),
            self.schema.mode() as u8
                | (u8::from(self.schema.token_windows) << 1)
                | (u8::from(centered) << 2)
                | (u8::from(confirm) << 3)
                | (u8::from(self.schema.verify_english_mentions) << 4),
            identity,
        );
        let schema_hash = fold_concepts_hash(base_hash, self.schema.concepts());
        let Engine::Deberta(model) = &self.engine else { return schema_hash };
        let crate::Backend::Table(table, ec) = &model.encoder else { return schema_hash };
        // The same checkpoint can produce different scores on different
        // artifacts or calibrated heads, even with the same schema.
        Fnv1a::new()
            .u64(schema_hash)
            .str(&table.artifact_sha256)
            .str(&table.execution.backend)
            .str(&table.execution.precision)
            .u32(table.compute_dtype)
            .usize(ec.max_sequence)
            .str(model.calibrated_projection_sha256.as_deref().unwrap_or_default())
            .finish()
    }
    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        self.annotate_batch(vec![input]).pop().expect("one result for one document")
    }

    /// Every document's windows go through the encoder together: documents
    /// are packed lazily to fill runs of up to the model's `batch_limit`
    /// windows, and each document's entities are decoded and its windows
    /// dropped as soon as its windows are scored. A document that does not
    /// pack keeps its own error.
    fn annotate_batch<'d>(&self, inputs: Vec<Refs<'d, Self>>) -> Vec<Result<Self::Writes, Error>> {
        let fail = |detail: String| Error::Annotator { annotator: Self::ID, detail };
        let model = match &self.engine {
            Engine::Deberta(m) => m,
            Engine::OpenSpan { model, label_states } => {
                return inputs
                    .into_iter()
                    .map(|(view, tokens, sentences)| {
                        let sentences = if self.schema.token_windows { None } else { sentences };
                        model
                            .annotate_tokens(&self.schema, label_states, view, tokens, sentences, &self.kinds)
                            .map_err(fail)
                    })
                    .collect();
            }
        };
        run_batch(DebertaBatch { annotator: self, model, inputs, work: crate::heads::Work::default() })
            .into_iter()
            .map(Result::flatten)
            .collect()
    }
}

struct DebertaBatch<'a, 'd> {
    annotator: &'a GlinerAnnotator,
    model: &'a Model,
    inputs: Vec<Refs<'d, GlinerAnnotator>>,
    work: crate::heads::Work,
}

// A centered proposal needs context from adjacent windows. Keep the
// ordinary single-pass path streaming and defer only document-wide work.
enum DocumentOutput {
    Direct(Entities, Decisions),
    Deferred(Vec<Window>, Vec<Vec<Candidate>>),
}

impl BatchDriver for DebertaBatch<'_, '_> {
    type Window = Window;
    type Acc = DocumentOutput;
    type Output = Result<(Entities, Decisions), Error>;
    type Error = Error;

    fn doc_count(&self) -> usize {
        self.inputs.len()
    }

    fn batch_limit(&self) -> usize {
        self.model.batch_limit()
    }

    fn pack(&mut self, doc: usize) -> Result<Vec<Window>, Error> {
        self.annotator.windows(self.model, self.inputs[doc])
    }

    fn init(&mut self, doc: usize, count: usize) -> Self::Acc {
        let schema = &self.annotator.schema;
        if schema.verify_english_mentions || (self.centered() && count > 1) {
            return DocumentOutput::Deferred(Vec::with_capacity(count), Vec::with_capacity(count));
        }
        let (entities, decisions) = self.annotator.empty_outputs(self.inputs[doc].0);
        DocumentOutput::Direct(entities, decisions)
    }

    fn fold(&mut self, doc: usize, acc: &mut Self::Acc, window: Window, candidates: Vec<Candidate>) {
        match acc {
            DocumentOutput::Direct(entities, decisions) => {
                let decoded = crate::decode(candidates, &self.annotator.schema);
                append(self.inputs[doc].1, window.tokens.start, decoded, entities, decisions);
            }
            DocumentOutput::Deferred(windows, scores) => {
                windows.push(window);
                scores.push(candidates);
            }
        }
    }

    fn finish(&mut self, doc: usize, acc: Self::Acc) -> Self::Output {
        let (windows, scores) = match acc {
            DocumentOutput::Direct(e, d) => return Ok((e, d)),
            DocumentOutput::Deferred(windows, scores) => (windows, scores),
        };
        let (view, tokens, _) = self.inputs[doc];
        let schema = &self.annotator.schema;
        let mut mentions = decode_windows(self.model, schema, &windows, scores, &mut self.work)
            .map_err(|detail| self.score_error(detail))?;
        if schema.verify_english_mentions {
            crate::english_verify::verify(self.model, schema, view, tokens, &windows, &mut self.work, &mut mentions)?;
        }
        let (mut entities, mut decisions) = self.annotator.empty_outputs(view);
        append(tokens, 0, mentions, &mut entities, &mut decisions);
        Ok((entities, decisions))
    }

    fn score(&mut self, packed: &[&PackedInput]) -> Result<Vec<Vec<Candidate>>, RunFailure> {
        // Centered windows propose candidates below the final threshold.
        let threshold = (!self.centered()).then(|| self.annotator.schema.threshold());
        self.model.score_batch_for(packed, &self.annotator.schema, threshold, &mut self.work)
    }

    fn score_error(&mut self, failure: RunFailure) -> Error {
        failure.into_error(GlinerAnnotator::ID)
    }

    fn is_poisoned(&self) -> bool {
        self.model.encoder_session_status().is_some_and(|s| s.poisoned)
    }

    fn record_batch_error(&mut self, error: &str) {
        self.model.record_batch_run_failure(error);
    }
}

impl GlinerAnnotator {
    /// One document's windows, or why it has none.
    fn windows(&self, model: &Model, (view, tokens, sentences): Refs<'_, Self>) -> Result<Vec<Window>, Error> {
        let sentences = if self.schema.token_windows { None } else { sentences };
        // An input over a limit goes on as the limit and two counts, which
        // a server may pass to its caller; any other refusal is a detail.
        crate::window::pack_windows(model, &self.schema, view, tokens, sentences).map_err(Self::refused)
    }

    pub(super) fn refused(r: Refusal) -> Error {
        match r {
            Refusal::Tokens { got } => Error::over_limit(Self::ID, "max_tokens", MAX_TOKENS, got),
            Refusal::Sequence { max, got } => Error::over_limit(Self::ID, "encoder max_sequence", max, got),
            Refusal::Prompt { max, got } => Error::over_limit(Self::ID, "label prompt max_sequence", max, got),
            Refusal::Other(detail) => Error::Annotator { annotator: Self::ID, detail },
        }
    }

    fn empty_outputs(&self, view: &View) -> (Entities, Decisions) {
        (
            Entities {
                spans: Spans::new(view.id()),
                tokens: Vec::new(),
                kind: Vec::new(),
                kinds: self.kinds.clone(),
                score: Vec::new(),
            },
            Decisions { logits: Vec::new(), threshold: self.schema.threshold() },
        )
    }
}

impl DebertaBatch<'_, '_> {
    fn centered(&self) -> bool {
        self.annotator.schema.token_windows && self.model.window_policy != crate::hailo_projection::WindowPolicy::Direct
    }
}

fn append(
    tokens: &Tokens,
    offset: usize,
    candidates: Vec<Candidate>,
    entities: &mut Entities,
    decisions: &mut Decisions,
) {
    let (starts, ends) = tokens.spans.columns();
    for c in candidates {
        let start = offset + c.start;
        let end = offset + c.end;
        entities.spans.push(Span::new(starts[start], ends[end - 1]));
        entities.tokens.push(IxRange::new(start as u32, end as u32));
        entities.kind.push(Tag(c.label as u16));
        entities.score.push(c.score as f64);
        decisions.logits.push(c.logit);
    }
}

/// Decode one document after the initial batched encoder pass. Empty rows
/// keep the positions and surrounding context of skipped verification windows.
fn decode_windows(
    model: &Model,
    schema: &ExtractionSchema,
    windows: &[Window],
    scored: Vec<Vec<Candidate>>,
    work: &mut crate::heads::Work,
) -> Result<Vec<Candidate>, RunFailure> {
    assert_eq!(windows.len(), scored.len(), "one candidate list per window");
    if model.window_policy != crate::hailo_projection::WindowPolicy::Direct && schema.token_windows && windows.len() > 1
    {
        return crate::centered::score(model, schema, windows, work, scored);
    }
    let mut out = Vec::new();
    for (w, raw) in windows.iter().zip(scored) {
        out.extend(crate::decode(raw, schema).into_iter().map(|mut c| {
            c.start += w.tokens.start;
            c.end += w.tokens.start;
            c
        }));
    }
    Ok(out)
}

pub(super) fn predict(
    model: &Model,
    schema: &ExtractionSchema,
    windows: &[Window],
    work: &mut crate::heads::Work,
    selected: Option<&[bool]>,
) -> Result<Vec<Candidate>, RunFailure> {
    let scored =
        windows
            .iter()
            .enumerate()
            .map(|(i, w)| {
                if selected.is_some_and(|s| !s[i]) {
                    Ok(Vec::new())
                } else {
                    model.score_window(&w.packed, schema, work)
                }
            })
            .collect::<Result<_, _>>()?;
    decode_windows(model, schema, windows, scored, work)
}

/// FNV-1a over the model config's JSON, the schema's labels, threshold
/// and decode mode, and the model identity. Every variable-length field
/// is length-prefixed, and the threshold's bits are taken after `+ 0.0`,
/// so `-0.0` and `0.0` hash alike.
fn config_hash(
    config: &[u8],
    labels: &[String],
    prompts: &[String],
    threshold: f32,
    mode: u8,
    model: &ModelRef,
) -> u64 {
    let mut h = Fnv1a::new();
    let mut field = |bytes: &[u8]| {
        h.bytes(&(bytes.len() as u64).to_le_bytes()).bytes(bytes);
    };
    field(config);
    field(&(labels.len() as u64).to_le_bytes());
    for label in labels {
        field(label.as_bytes());
    }
    if labels != prompts {
        for prompt in prompts {
            field(prompt.as_bytes());
        }
    }
    field(&(threshold + 0.0).to_bits().to_le_bytes());
    field(&[mode]);
    for part in [&model.id, &model.revision, &model.sha256] {
        field(part.as_bytes());
    }
    h.finish()
}

fn schema_kinds(schema: &ExtractionSchema) -> Arc<TagSet> {
    let labels: Vec<_> = schema.labels().iter().map(String::as_str).collect();
    TagSet::try_with_concepts("turbo:gliner-types", &labels, schema.concepts().to_vec())
        .expect("ExtractionSchema validates concept IRIs and scheme ids")
}

fn fold_concepts_hash(base: u64, concepts: &[TagConcept]) -> u64 {
    if concepts.is_empty() {
        return base;
    }
    let mut h = Fnv1a::new();
    h.u64(base).usize(concepts.len());
    for c in concepts {
        for opt in [&c.iri, &c.scheme] {
            match opt {
                None => {
                    h.u8(0);
                }
                Some(v) => {
                    h.u8(1).str(v);
                }
            }
        }
    }
    h.finish()
}

#[cfg(test)]
mod hash_tests {
    use super::*;

    #[test]
    fn merged_config_hash_values_are_preserved() {
        let model = ModelRef { id: "model".into(), revision: "rev".into(), sha256: "digest".into() };
        let labels = vec!["person".into(), "pläce".into()];
        let values = [
            config_hash(b"{}", &[], &[], 0.0, 0, &model),
            config_hash(b"{}", &labels, &labels, -0.0, 0, &model),
            config_hash(b"{}", &labels, &labels, 0.0, 0, &model),
            config_hash(b"{\"x\":1}", &labels, &labels, 0.5, 1, &model),
            config_hash(b"{}", &["ab".into(), "c".into()], &["ab".into(), "c".into()], 0.5, 2, &model),
            config_hash(b"{}", &["a".into(), "bc".into()], &["a".into(), "bc".into()], 0.5, 2, &model),
        ];
        assert_eq!(
            values,
            [
                9266100171189233566,
                1346310481041391278,
                1346310481041391278,
                2144601169207960186,
                2955565300295920268,
                9442726282928443616,
            ]
        );
    }

    #[test]
    fn config_hash_is_fnv_and_folds_negative_zero_threshold() {
        let model = ModelRef { id: "m".into(), revision: "r".into(), sha256: "s".into() };
        let labels = vec!["person".to_string(), "place".to_string()];
        let hash = |t: f32, labels: &[String]| config_hash(b"{}", labels, labels, t, 0, &model);
        assert_eq!(hash(-0.0, &labels), hash(0.0, &labels));
        assert_ne!(hash(0.5, &labels), hash(0.0, &labels));
        assert_ne!(hash(0.5, &labels), hash(0.5, &["personplace".to_string()]));
        assert_eq!(hash(0.5, &labels), hash(0.5, &labels));
    }
}
