//! Native GLiNER markerV0 inference on the shared DeBERTa-v3 encoder.
//! No external inference engine. See docs/gliner.md for the supported profile.
mod codec;
mod config;
mod device;
mod features;
mod hailo_projection;
mod heads;
mod lora;
pub mod open_span;
mod output;
mod overlap;
pub mod package;
mod packing;
mod precision;
mod precision_codec;
mod precision_eval;
mod precision_evidence;
mod precision_rules;
mod profile;
mod projection;
mod recurrent;
mod runs;
mod schema;
mod subwords;
pub mod train;
mod window;
pub use codec::{codecs, register_codecs};
pub use config::Config;
pub use open_span::OpenSpanModel;
pub use output::{Decisions, GlinerAnnotator};
pub use packing::PackedInput;
pub use precision::{HybridPrecision, PrecisionCandidate, PrecisionCandidates, PrecisionDecision, PrecisionRejection};
pub use precision_eval::{FalsePositive, PrecisionEvaluation, PrecisionMetrics};
pub use precision_evidence::precision_evidence;
pub use profile::StageProfile;
pub use runs::BatchRunTelemetry;
pub use schema::{Decode, ExtractionSchema, MAX_LABELS};
use std::path::Path;
use std::sync::{Mutex, PoisonError};
pub use subwords::GlinerSubwords;
use turbo::{deberta::Encoder, sentencepiece::SentencePiece};
use turbo_analysis::ModelRef;
use turbo_analysis_embed::{EncoderOptions, RunFailure};

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub start: usize,
    pub end: usize,
    pub label: usize,
    pub logit: f32,
    pub score: f32,
}
/// Immutable checkpoint, safe to share between documents. Workspace is per call.
pub struct Model {
    encoder: Backend,
    heads: heads::Heads,
    config: Config,
    tokenizer: SentencePiece,
    identity: ModelRef,
    checkpoint_sha256: Option<String>,
    calibrated_projection_sha256: Option<String>,
    lora: Option<lora::State>,
    batch_telemetry: Mutex<BatchRunTelemetry>,
}
/// Where the encoder runs: the CPU encoder itself, or a core bundle through
/// the backend table on any device (device.rs).
enum Backend {
    Cpu(Encoder),
    Table(Box<device::Table>, turbo::deberta::Config),
}
impl Backend {
    fn config(&self) -> &turbo::deberta::Config {
        match self {
            Backend::Cpu(e) => e.config(),
            Backend::Table(_, c) => c,
        }
    }
}
impl Model {
    pub fn new(
        encoder: Encoder,
        config: Config,
        heads: &[u8],
        sentencepiece: &[u8],
        identity: ModelRef,
    ) -> Result<Self, String> {
        Self::with(Backend::Cpu(encoder), config, heads, sentencepiece, identity)
    }
    /// The same heads and tokenizer over the DeBERTa-v2 core bundle at
    /// `encoder`, on the device `options` names (cpu, cuda, levelzero),
    /// through the backend table. Its longest sequence is the session's.
    pub fn open_on(
        encoder: &Path,
        options: &EncoderOptions,
        config: Config,
        heads: &[u8],
        sentencepiece: &[u8],
        identity: ModelRef,
    ) -> Result<Self, String> {
        let snapshot = turbo::bundle::BundleSnapshot::open(encoder).map_err(|e| e.to_string())?;
        Self::open_from_snapshot(&snapshot, options, config, heads, sentencepiece, identity, None)
            .map_err(|e| e.to_string())
    }

    fn open_from_snapshot(
        snapshot: &turbo::bundle::BundleSnapshot,
        options: &EncoderOptions,
        config: Config,
        heads: &[u8],
        sentencepiece: &[u8],
        identity: ModelRef,
        verified: Option<turbo::bundle::VerifiedWeights>,
    ) -> Result<Self, turbo::status::Error> {
        let (table, ec) = device::Table::open(snapshot, options, verified)?;
        let calibrated =
            hailo_projection::read(snapshot.bundle(), &table.execution.backend, &table.artifact_sha256, heads)?;
        let mut model = Self::with(Backend::Table(Box::new(table), ec), config, heads, sentencepiece, identity)
            .map_err(turbo::status::invalid)?;
        if let Some(bytes) = calibrated {
            model.heads.apply_hailo_projection(&bytes).map_err(turbo::status::invalid)?;
            model.calibrated_projection_sha256 = Some(turbo::bundle::sha256_hex(&bytes));
        }
        Ok(model)
    }
    fn with(
        encoder: Backend,
        config: Config,
        heads: &[u8],
        sentencepiece: &[u8],
        identity: ModelRef,
    ) -> Result<Self, String> {
        if heads.len() > 256 << 20 || sentencepiece.len() > 16 << 20 {
            return Err("gliner package byte limit exceeded".into());
        }
        config.check(encoder.config())?;
        let ((lstm_device, lstm_precision), heads_device) = match &encoder {
            Backend::Cpu(_) => {
                ((turbo::device::Device::Cpu, turbo::device::Precision::Model), turbo::device::Device::Cpu)
            }
            Backend::Table(t, _) => (t.lstm_target, t.heads_target),
        };
        let heads = heads::Heads::load_on(&config, encoder.config(), heads, lstm_device, lstm_precision, heads_device)?;
        let tokenizer = SentencePiece::parse(sentencepiece).map_err(|e| e.message)?;
        if tokenizer.len() > encoder.config().vocabulary {
            return Err("gliner tokenizer exceeds encoder vocabulary".into());
        }
        Ok(Self {
            encoder,
            heads,
            config,
            tokenizer,
            identity,
            checkpoint_sha256: None,
            calibrated_projection_sha256: None,
            lora: None,
            batch_telemetry: Mutex::new(BatchRunTelemetry::default()),
        })
    }
    /// The same model with `sessions` encoder sessions on its core bundle,
    /// so that many calls encode at the same time; each one more is a
    /// session on the loaded bundle, its weights loaded once. The CPU
    /// encoder itself holds no session and runs any number of calls at
    /// once, so it is returned as it is.
    pub fn with_sessions(mut self, sessions: u32) -> Result<Self, turbo::status::Error> {
        if let Backend::Table(table, _) = &mut self.encoder {
            table.open_sessions(sessions)?;
        }
        Ok(self)
    }
    /// The same model with `gate` in front of its core encoder sessions:
    /// each call's encoder run asks it for leave first, so the host
    /// bounds how long a call waits for a session, and a refused run is
    /// that call's error. The warming pass asks no gate. The CPU encoder
    /// itself holds no session, so it is returned as it is.
    pub fn with_run_gate(mut self, gate: std::sync::Arc<dyn turbo_analysis_embed::encoder::RunGate>) -> Self {
        if let Backend::Table(table, _) = &mut self.encoder {
            table.set_run_gate(gate);
        }
        self
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    /// Windows one call encodes in a single run: the core session's rows
    /// (`EncoderOptions::max_batch`), or 1 for the CPU encoder itself and
    /// for a model with LoRA adapters.
    pub fn batch_limit(&self) -> usize {
        match &self.encoder {
            Backend::Table(t, _) if self.lora.is_none() => t.max_batch(),
            _ => 1,
        }
    }
    pub fn context_limit(&self) -> usize {
        self.encoder_config().max_sequence
    }
    /// The model/package's declared maximum sequence length before session overrides.
    pub fn model_max_seq(&self) -> usize {
        match &self.encoder {
            Backend::Cpu(e) => e.config().max_sequence,
            Backend::Table(t, _) => t.model_max_seq,
        }
    }
    /// Where the encoder runs: None for the CPU encoder itself, else the
    /// backend, device and precision of its session on the backend table.
    pub fn execution(&self) -> Option<&turbo_analysis::Execution> {
        match &self.encoder {
            Backend::Cpu(_) => None,
            Backend::Table(t, _) => Some(&t.execution),
        }
    }
    /// Session compute dtype (`TURBO_DTYPE_*`), or None for the CPU encoder.
    pub fn compute_dtype(&self) -> Option<u32> {
        match &self.encoder {
            Backend::Cpu(_) => None,
            Backend::Table(t, _) => Some(t.compute_dtype),
        }
    }
    /// Full runtime and session placement read back after opening the encoder.
    pub fn session_placement(&self) -> Option<&turbo_analysis_embed::SessionPlacement> {
        match &self.encoder {
            Backend::Cpu(_) => None,
            Backend::Table(t, _) => Some(&t.placement),
        }
    }
    #[cfg(feature = "_test-session-run")]
    #[doc(hidden)]
    pub fn with_encoder_run_for_test(&self, execute: impl FnOnce()) {
        match &self.encoder {
            Backend::Table(table, _) => table.with_encoder_run_for_test(execute),
            Backend::Cpu(_) => panic!("test requires a core encoder session"),
        }
    }

    #[cfg(feature = "_test-session-run")]
    #[doc(hidden)]
    pub fn fail_encoder_for_test(&self, code: Option<i32>) {
        match &self.encoder {
            Backend::Table(table, _) => table.fail_encoder_for_test(code),
            Backend::Cpu(_) => panic!("test requires a core encoder session"),
        }
    }

    /// Activity and poison state of the core encoder sessions as one, when
    /// present: active when any session runs, poisoned when any is.
    pub fn encoder_session_status(&self) -> Option<turbo_analysis_embed::encoder::SessionRunStatus> {
        match &self.encoder {
            Backend::Cpu(_) => None,
            Backend::Table(t, _) => Some(t.session_status()),
        }
    }

    /// Activity and poison state of each core encoder session; none for
    /// the CPU encoder itself.
    pub fn encoder_session_statuses(&self) -> Vec<turbo_analysis_embed::encoder::SessionRunStatus> {
        match &self.encoder {
            Backend::Cpu(_) => Vec::new(),
            Backend::Table(t, _) => t.session_statuses(),
        }
    }

    /// Multi-document batch run failures recorded before per-document retry,
    /// counted since this model was loaded; nothing resets them.
    pub fn batch_run_telemetry(&self) -> BatchRunTelemetry {
        self.batch_telemetry.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub(crate) fn record_batch_run_failure(&self, error: &str) {
        self.batch_telemetry.lock().unwrap_or_else(PoisonError::into_inner).record(error);
    }

    /// Where the recurrent word-level BiLSTM runs.
    pub fn lstm_device(&self) -> turbo::device::Device {
        self.heads.lstm_device()
    }
    /// The precision of the recurrent word-level BiLSTM.
    pub fn lstm_precision(&self) -> turbo::device::Precision {
        self.heads.lstm_precision()
    }
    /// Where the projection, boundary MLP, and span-scoring heads run.
    pub fn heads_device(&self) -> turbo::device::Device {
        self.heads.heads_device()
    }
    pub(crate) fn encoder_config(&self) -> &turbo::deberta::Config {
        self.encoder.config()
    }
    /// Digest of the source encoder and head weights checked during package loading.
    pub fn checkpoint_sha256(&self) -> Option<&str> {
        self.checkpoint_sha256.as_deref()
    }

    pub fn identity(&self) -> &ModelRef {
        &self.identity
    }
    pub fn pack(&self, words: &[&str], schema: &ExtractionSchema) -> Result<PackedInput, String> {
        packing::pack(&self.tokenizer, &self.config, self.encoder.config(), words, schema)
    }
    pub fn predict(&self, words: &[&str], schema: &ExtractionSchema) -> Result<Vec<Candidate>, String> {
        let p = self.pack(words, schema)?;
        let cands = self.score_packed_for(&p, schema, Some(schema.threshold()), &mut heads::Work::default())?;
        Ok(decode(cands, schema))
    }
    /// The encoder's states the heads read for `p`: each prompt's marker
    /// row, then each word's first-subword row, [prompts + words, hidden].
    pub fn states(&self, p: &PackedInput, schema: &ExtractionSchema) -> Result<Vec<f32>, String> {
        p.check(&self.config, self.encoder.config(), schema.labels().len())?;
        if let Some(out) = self.lora_selected(p)? {
            return Ok(out);
        }
        let mut out = Vec::new();
        match &self.encoder {
            Backend::Cpu(e) => {
                let h = e.encode(&p.ids, &vec![true; p.ids.len()]).map_err(|e| e.message)?;
                for &at in p.prompts.iter().chain(&p.words) {
                    out.extend_from_slice(&h.data()[at * h.width()..(at + 1) * h.width()]);
                }
            }
            Backend::Table(t, _) => t.states(&[p], &mut out).map_err(|failure| failure.detail)?,
        }
        Ok(out)
    }
    /// All valid span/label pairs in start, width, label order. Positions are
    /// first-subword positions; prompts use the ENT marker hidden state.
    pub fn score_packed(&self, p: &PackedInput, schema: &ExtractionSchema) -> Result<Vec<Candidate>, String> {
        self.score_packed_with_work(p, schema, &mut heads::Work::default())
    }
    pub(crate) fn score_packed_with_work(
        &self,
        p: &PackedInput,
        schema: &ExtractionSchema,
        work: &mut heads::Work,
    ) -> Result<Vec<Candidate>, String> {
        self.score_packed_for(p, schema, None, work)
    }
    pub(crate) fn score_packed_for(
        &self,
        p: &PackedInput,
        schema: &ExtractionSchema,
        threshold: Option<f32>,
        work: &mut heads::Work,
    ) -> Result<Vec<Candidate>, String> {
        p.check(&self.config, self.encoder.config(), schema.labels().len())?;
        let width = self.encoder.config().hidden;
        if self.lora.is_some() {
            let adapted = self.lora_forward(&p.ids)?;
            let adapted = adapted.last().ok_or("gliner LoRA needs an encoder layer")?;
            return self.heads.score_for(
                &adapted.out,
                width,
                &p.prompts,
                &p.words,
                self.config.max_width,
                threshold,
                work,
            );
        }
        match &self.encoder {
            Backend::Cpu(e) => {
                let h = e.encode(&p.ids, &vec![true; p.ids.len()]).map_err(|e| e.message)?;
                self.heads.score_for(h.data(), h.width(), &p.prompts, &p.words, self.config.max_width, threshold, work)
            }
            Backend::Table(..) => {
                let mut scored = self.score_batch_for(&[p], schema, threshold, work).map_err(|f| f.detail)?;
                Ok(scored.pop().unwrap_or_default())
            }
        }
    }
    /// [`score_packed`](Self::score_packed) for each of `packed`, in order.
    /// On a core bundle, up to [`batch_limit`](Self::batch_limit) of them
    /// go through the encoder as the rows of one run; the heads then read
    /// each one's states apart, so an input's candidates do not depend on
    /// the inputs it ran beside, past the encoder's own tolerance.
    pub fn score_batch(
        &self,
        packed: &[&PackedInput],
        schema: &ExtractionSchema,
    ) -> Result<Vec<Vec<Candidate>>, String> {
        self.score_batch_with_work(packed, schema, &mut heads::Work::default())
    }
    pub(crate) fn score_batch_with_work(
        &self,
        packed: &[&PackedInput],
        schema: &ExtractionSchema,
        work: &mut heads::Work,
    ) -> Result<Vec<Vec<Candidate>>, String> {
        self.score_batch_for(packed, schema, None, work).map_err(|failure| failure.detail)
    }
    /// A failure says whether it was only a run gate's refusal for now.
    pub(crate) fn score_batch_for(
        &self,
        packed: &[&PackedInput],
        schema: &ExtractionSchema,
        threshold: Option<f32>,
        work: &mut heads::Work,
    ) -> Result<Vec<Vec<Candidate>>, RunFailure> {
        let mut scored = Vec::with_capacity(packed.len());
        self.score_runs(packed, schema, threshold, work, &mut scored)?;
        Ok(scored)
    }
    /// [`score_batch_for`](Self::score_batch_for) into `scored`, which on a
    /// failure holds the candidates of the runs before the one that failed.
    pub(crate) fn score_runs(
        &self,
        packed: &[&PackedInput],
        schema: &ExtractionSchema,
        threshold: Option<f32>,
        work: &mut heads::Work,
        scored: &mut Vec<Vec<Candidate>>,
    ) -> Result<(), RunFailure> {
        let table = match &self.encoder {
            Backend::Table(t, _) if self.lora.is_none() => t,
            _ => {
                for p in packed {
                    scored.push(self.score_packed_for(p, schema, threshold, work)?);
                }
                return Ok(());
            }
        };
        let width = self.encoder.config().hidden;
        let runs: Vec<_> = packed.chunks(table.max_batch()).collect();
        let encode = |run: &&[&PackedInput], states: &mut Vec<f32>| {
            for p in *run {
                p.check(&self.config, self.encoder.config(), schema.labels().len())?;
            }
            table.states(run, states)
        };
        // Each input's prompts' and words' states, one row each, in order,
        // one input after another.
        let heads = |run: &&[&PackedInput], states: &[f32]| {
            let (mut at, mut read) = (0, Vec::with_capacity(run.len()));
            for p in *run {
                let n = p.prompts.len() + p.words.len();
                read.push(self.heads_over(p, &states[at * width..(at + n) * width], threshold, work)?);
                at += n;
            }
            scored.append(&mut read);
            Ok(())
        };
        overlap::each_run(&runs, self.overlaps(), encode, heads)
    }

    /// Whether the heads may read one run while the encoder computes the
    /// next. Never with LoRA adapters, which only the CPU encoder takes.
    fn overlaps(&self) -> bool {
        overlap::apart(self.execution().map(|e| e.backend.as_str()), self.heads_device())
    }

    /// Windows worth handing to one [`score_batch_for`](Self::score_batch_for).
    pub(crate) fn call_limit(&self) -> usize {
        self.batch_limit() * if self.overlaps() { overlap::RUNS } else { 1 }
    }

    /// The heads over one input's states, its prompts' rows then its
    /// words', as a core bundle's run gives them.
    fn heads_over(
        &self,
        p: &PackedInput,
        own: &[f32],
        threshold: Option<f32>,
        work: &mut heads::Work,
    ) -> Result<Vec<Candidate>, String> {
        #[cfg(test)]
        {
            HEADS_THRESHOLD.with(|t| t.set(Some(threshold)));
            if HEADS_LEFT.replace(HEADS_LEFT.get().saturating_sub(1)) == 0 {
                return Err("an injected heads failure".into());
            }
        }
        let (np, nw) = (p.prompts.len(), p.words.len());
        let (prompts, words): (Vec<usize>, Vec<usize>) = ((0..np).collect(), (np..np + nw).collect());
        let width = self.encoder.config().hidden;
        self.heads.score_for(own, width, &prompts, &words, self.config.max_width, threshold, work)
    }

    /// One short pass before any call reaches the model: a one-word input
    /// run as a call runs it, on a core bundle its encoder run on each
    /// session once in every frame it has and the heads over the last run's
    /// states. What a session sets up on its first run happens here, and a
    /// model that loads but cannot run says so, with the status a served
    /// call would get: a failed session run keeps the core's, an input over
    /// a limit is `CAPACITY`, and any other failure `INTERNAL`.
    pub fn warm(&self) -> Result<(), turbo::status::Error> {
        use turbo::status::{CAPACITY, Error, INTERNAL};
        const WARM: &str = "warm";
        let internal = |m: String| Error::new(INTERNAL, format!("gliner warm: {m}"));
        let schema = ExtractionSchema::new(vec![WARM.into()], 0.5, Decode::Flat).map_err(internal)?;
        // A limit the input is over is CAPACITY, as a served call's is.
        let packed = packing::pack_refused(&self.tokenizer, &self.config, self.encoder.config(), &[WARM], &schema)
            .map_err(|r| match r {
                window::Refusal::Other(m) => internal(m),
                over => Error::new(CAPACITY, format!("gliner warm: {}", String::from(over))),
            })?;
        // The heads get the threshold a served call gives them, which
        // picks the device heads' compacting path.
        let (threshold, work) = (Some(schema.threshold()), &mut heads::Work::default());
        match &self.encoder {
            // No other encoder run: one whose status the heads' string
            // errors flatten cannot fail here.
            Backend::Table(table, _) if self.lora.is_none() => {
                packed.check(&self.config, self.encoder.config(), schema.labels().len()).map_err(internal)?;
                let states = table.warm(&packed)?;
                self.heads_over(&packed, &states, threshold, work).map(drop).map_err(internal)
            }
            Backend::Table(table, _) => {
                table.warm(&packed)?;
                self.score_packed_for(&packed, &schema, threshold, work).map(drop).map_err(internal)
            }
            Backend::Cpu(_) => self.score_packed_for(&packed, &schema, threshold, work).map(drop).map_err(internal),
        }
    }
}
#[cfg(test)]
thread_local! {
    /// Test only: the threshold this thread's last core-bundle heads call
    /// was given.
    pub(crate) static HEADS_THRESHOLD: std::cell::Cell<Option<Option<f32>>> = const { std::cell::Cell::new(None) };
    /// Test only: how many windows the heads read on this thread before
    /// they fail.
    pub(crate) static HEADS_LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Stable logit-priority decoding. Nested mode allows containment but rejects
/// crossing intervals and multiple labels on exactly the same interval.
pub fn decode(candidates: Vec<Candidate>, schema: &ExtractionSchema) -> Vec<Candidate> {
    decode_with_thresholds(candidates, schema, &[schema.threshold()]).expect("one uniform GLiNER threshold")
}

/// Applies a threshold to each candidate by label, then resolves all labels
/// together. The schema supplies the decode mode and prompt-independent rules.
pub fn decode_with_thresholds(
    mut candidates: Vec<Candidate>,
    schema: &ExtractionSchema,
    thresholds: &[f32],
) -> Result<Vec<Candidate>, String> {
    if thresholds.is_empty() || thresholds.iter().any(|x| !x.is_finite() || !(0.0..=1.0).contains(x)) {
        return Err("GLiNER thresholds must be finite and in [0,1]".into());
    }
    let mut accepted = Vec::with_capacity(candidates.len());
    for c in candidates.drain(..) {
        let &threshold = if thresholds.len() == 1 {
            &thresholds[0]
        } else {
            thresholds.get(c.label).ok_or("GLiNER candidate has no label threshold")?
        };
        if c.logit.is_finite()
            && c.score.is_finite()
            && (c.score > threshold || (threshold == 0.5 && c.logit > 0.0 && c.score >= 0.5))
        {
            accepted.push(c);
        }
    }
    accepted.sort_by(|a, b| b.logit.total_cmp(&a.logit).then_with(|| b.score.total_cmp(&a.score)));
    let mut out: Vec<Candidate> = Vec::new();
    for c in accepted {
        if out.iter().any(|b| {
            let overlaps = c.start < b.end && b.start < c.end;
            let contains = (c.start <= b.start && c.end >= b.end) || (b.start <= c.start && b.end >= c.end);
            overlaps && (schema.mode() == Decode::Flat || !contains || (c.start == b.start && c.end == b.end))
        }) {
            continue;
        }
        out.push(c);
    }
    out.sort_by_key(|c| (c.start, c.end));
    Ok(out)
}

#[cfg(test)]
mod tests;
