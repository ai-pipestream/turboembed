//! GLiREL's zero-shot relation classification on the native DeBERTa-v3
//! encoder, as a [`RelationScorer`] and on its own.
//!
//! GLiREL (`jackboyla/glirel-large-v0`, CC BY-NC-SA 4.0) takes the
//! entities as given and scores every ordered pair of them against each
//! label. The checkpoint is a `torch.save` file; `turbo-bundle
//! glirel-convert` reads it as data and writes a package: the encoder as a
//! native DeBERTa package, the heads as safetensors and `glirel.json`. This
//! module reads only that package and the tokenizer's `spm.model`.
//!
//! One encoder pass reads every label and the text (`prompt`); the heads
//! (`heads`) project the rows read, run the LSTM over the text's words,
//! build each entity from its first and last word and each pair from its
//! two entities, and score a pair against a label by the dot product with
//! the label's representation. A pair's score is the logistic of that
//! logit. As a scorer, a mention whose span does not start and end on word
//! boundaries scores 0.

mod annotate;
pub mod heads;
pub mod prompt;
pub mod words;

use std::fs;
use std::path::Path;

use serde_json::Value;
use turbo::deberta::package::{CORE_BUNDLE_SUBDIR, ENCODER_SUBDIR, PackageManifest, digest};
use turbo::safetensors::File;
use turbo::sentencepiece::SentencePiece;
use turbo::status::{Error, UNSUPPORTED_OPTION, invalid};
use turbo_analysis::{ModelRef, Span};

use crate::encoder::{DebertaEncoder, EncoderOptions, EncoderStates, EverySession};
use crate::zeroshot::{Mention, RelationError, RelationScorer};
use heads::Heads;
use prompt::{Prompt, Specials};
use words::Word;

/// Whether the heads may read an encoder on `backend`. On the NPU about one
/// token row in a thousand of this encoder amplifies the F16 rounding past
/// the limits GLiNER's rows are held to (docs/npu.md), so no compiled encoder
/// is served there, whatever the package carries.
fn reads_from(backend: &str) -> Result<(), Error> {
    if backend != "npu" {
        return Ok(());
    }
    Err(Error::new(
        UNSUPPORTED_OPTION,
        "GLiREL: its encoder misses the accuracy limits on the npu backend; use cpu, cuda, levelzero or metal",
    ))
}

/// One encoder pass and the heads that do not depend on the entities.
pub struct Pass<'a> {
    prompt: Prompt<'a>,
    lstm: Vec<f32>,
    types: Vec<f32>,
}

impl<'a> Pass<'a> {
    pub fn prompt(&self) -> &Prompt<'a> {
        &self.prompt
    }

    /// The LSTM's row for each word, `[words][H]`.
    pub fn lstm(&self) -> &[f32] {
        &self.lstm
    }

    /// Each label's representation, `[labels][H]`.
    pub fn types(&self) -> &[f32] {
        &self.types
    }
}

/// One relation at or above a threshold: its head and tail entities (indexes
/// into the entities given), its label's index and its score.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Extracted {
    pub head: usize,
    pub tail: usize,
    pub label: usize,
    pub score: f32,
}

/// A GLiREL package on the native encoder.
pub struct GlirelRelations {
    encoder: DebertaEncoder,
    heads: Heads,
    tokenizer: SentencePiece,
    specials: Specials,
    model: ModelRef,
    max_words: usize,
    pub(super) config: crate::neural::Config,
}

fn bad(what: impl std::fmt::Display) -> RelationError {
    RelationError::Scorer(format!("GLiREL input: {what}"))
}

impl GlirelRelations {
    /// Load a GLiREL package from a single directory (`encoder/`,
    /// `encoder-bundle/`, `encoder-seal.json`) on `options`.
    pub fn open_package_on(package: &Path, options: &EncoderOptions) -> Result<Self, Error> {
        let spm = if package.join("spm.model").is_file() {
            package.join("spm.model")
        } else {
            package.join(CORE_BUNDLE_SUBDIR).join("spm.model")
        };
        let encoder = DebertaEncoder::open_package_on(package, options)?;
        encoder.execution().map_or(Ok(()), |e| reads_from(&e.backend))?;
        Self::load_with(encoder, package, &spm).map_err(invalid)
    }

    /// Load a GLiREL package from a single directory on CPU through its core bundle.
    pub fn open_package(package: &Path) -> Result<Self, String> {
        Self::open_package_on(package, &EncoderOptions::default()).map_err(|e| e.to_string())
    }

    /// The model from a package `turbo-bundle glirel-convert` wrote and the
    /// tokenizer it was written with.
    pub fn load(package: &Path, spm: &Path) -> Result<Self, String> {
        let (_, encoder) = PackageManifest::load(&package.join(ENCODER_SUBDIR)).map_err(|e| e.message)?;
        Self::load_with(encoder.into(), package, spm)
    }

    /// As [`load`](Self::load), on an encoder already opened: the CPU
    /// encoder, or a core bundle of the package's encoder on a device
    /// ([`DebertaEncoder::open`]).
    pub fn load_with(encoder: DebertaEncoder, package: &Path, spm: &Path) -> Result<Self, String> {
        let read = |p: &Path| fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
        let meta: Value = serde_json::from_slice(&read(&package.join("glirel.json"))?).map_err(|e| e.to_string())?;
        let field = |k: &str| meta.get(k).ok_or_else(|| format!("glirel.json: no {k}"));
        let text = |k: &str| field(k)?.as_str().map(str::to_owned).ok_or_else(|| format!("glirel.json: {k}"));
        let id =
            |k: &str| field(k)?.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| format!("glirel.json: {k}"));
        if meta.get("version").and_then(Value::as_u64) != Some(1) {
            return Err("glirel.json: version 1 only".into());
        }
        let heads_bytes = read(&package.join("heads.safetensors"))?;
        if digest(&heads_bytes) != text("heads_sha256")? {
            return Err("GLiREL heads do not match their recorded digest".into());
        }
        let heads = Heads::load_on(
            &File::parse("GLiREL heads", &heads_bytes).map_err(|e| e.message)?,
            encoder.config().hidden,
            encoder.lstm_target(),
            encoder.heads_target(),
        )?;
        let tokenizer = SentencePiece::parse(&read(spm)?).map_err(|e| e.message)?;
        if digest(&read(spm)?) != text("spm_sha256")? {
            return Err("spm.model is not the one the package was written with".into());
        }
        let specials = Specials { cls: id("cls")?, sep: id("sep")?, rel: id("rel")? };
        let model = ModelRef { id: text("repository")?, revision: text("revision")?, sha256: text("sha256")? };
        let max_words = field("max_words")?.as_u64().ok_or("glirel.json: max_words")? as usize;
        Self::new(encoder, heads, tokenizer, specials, model, max_words)
    }

    /// The model from its parts; the special tokens must be inside the
    /// encoder's vocabulary and the heads must read its width.
    pub fn new(
        encoder: impl Into<DebertaEncoder>,
        mut heads: Heads,
        tokenizer: SentencePiece,
        specials: Specials,
        model: ModelRef,
        max_words: usize,
    ) -> Result<Self, String> {
        let encoder = encoder.into();
        encoder.execution().map_or(Ok(()), |e| reads_from(&e.backend)).map_err(|e| e.message)?;
        let v = encoder.config().vocabulary as u32;
        if [specials.cls, specials.sep, specials.rel].iter().any(|&t| t >= v) {
            return Err("a GLiREL special token outside the encoder vocabulary".into());
        }
        if heads.encoder_width != encoder.config().hidden {
            return Err("GLiREL heads and encoder widths differ".into());
        }
        let (lstm_target, heads_target) = (encoder.lstm_target(), encoder.heads_target());
        if heads.lstm_target() != lstm_target || heads.heads_device() != heads_target {
            heads.place_on(lstm_target, heads_target)?;
        }
        Ok(GlirelRelations {
            encoder,
            heads,
            tokenizer,
            specials,
            model,
            max_words,
            config: crate::neural::Config::default(),
        })
    }

    pub fn model(&self) -> &ModelRef {
        &self.model
    }

    /// The longest prompt, in subwords, the encoder takes.
    pub fn context_limit(&self) -> usize {
        self.encoder.config().max_sequence
    }

    /// The model/package's declared maximum sequence length before session overrides.
    pub fn model_max_seq(&self) -> usize {
        self.encoder.model_max_seq()
    }

    /// The longest text GLiREL reads, in words (its `max_len`).
    pub fn max_words(&self) -> usize {
        self.max_words
    }

    /// Where the encoder runs: None for the CPU encoder itself.
    pub fn execution(&self) -> Option<&turbo_analysis::Execution> {
        self.encoder.execution()
    }

    /// Session compute dtype (`TURBO_DTYPE_*`), or None for the CPU encoder.
    pub fn compute_dtype(&self) -> Option<u32> {
        self.encoder.compute_dtype()
    }

    #[cfg(feature = "_test-session-run")]
    #[doc(hidden)]
    pub fn with_encoder_run_for_test(&self, execute: impl FnOnce()) {
        self.encoder.with_encoder_run_for_test(execute);
    }

    #[cfg(feature = "_test-session-run")]
    #[doc(hidden)]
    pub fn fail_encoder_for_test(&self, code: Option<i32>) {
        self.encoder.fail_encoder_for_test(code);
    }

    /// Activity and poison state of the core encoder sessions as one, when
    /// present: active when any session runs, poisoned when any is.
    pub fn encoder_session_status(&self) -> Option<turbo_analysis_embed::encoder::SessionRunStatus> {
        self.encoder.session_status()
    }

    /// Activity and poison state of each core encoder session; none for
    /// the CPU encoder itself.
    pub fn encoder_session_statuses(&self) -> Vec<turbo_analysis_embed::encoder::SessionRunStatus> {
        self.encoder.session_statuses()
    }

    /// The same model with `sessions` encoder sessions on its core bundle,
    /// so that many calls encode at the same time
    /// ([`DebertaEncoder::open_sessions`]). A relation call is one row, so
    /// a session takes one row a run.
    pub fn with_sessions(mut self, sessions: u32) -> Result<Self, Error> {
        self.encoder.open_sessions(sessions)?;
        Ok(self)
    }

    /// The same model with `gate` in front of its core encoder sessions
    /// ([`DebertaEncoder::set_run_gate`]): each call's encoder run asks it
    /// for leave first, so the host bounds how long a call waits for a
    /// session.
    pub fn with_run_gate(mut self, gate: std::sync::Arc<dyn turbo_analysis_embed::encoder::RunGate>) -> Self {
        self.encoder.set_run_gate(gate);
        self
    }

    /// Full runtime and session placement read back after opening the encoder.
    pub fn session_placement(&self) -> Option<&turbo_analysis_embed::SessionPlacement> {
        self.encoder.session_placement()
    }

    /// Where the word-level BiLSTM runs.
    pub fn recurrent_device(&self) -> turbo::device::Device {
        self.heads.recurrent_device()
    }

    /// Where projection, entity pooling/MLP, and pair-label scoring run.
    pub fn heads_device(&self) -> turbo::device::Device {
        self.heads.heads_device()
    }

    /// The input for `labels` over `text`, without running the model.
    pub fn prompt<'a>(&self, text: &'a str, labels: &[&str]) -> Result<Prompt<'a>, RelationError> {
        let p = prompt::build(&self.tokenizer, &self.specials, text, labels)
            .ok_or_else(|| bad("a label with no subwords"))?;
        if p.words.len() > self.max_words {
            return Err(RelationError::OverLimit { limit: "glirel max_len", max: self.max_words, got: p.words.len() });
        }
        Ok(p)
    }

    /// One short pass before any call reaches the model, as
    /// `Gliner2Relations::warm` runs one: a one-word text with one label,
    /// its encoder run on each session once (`EverySession`) and the heads
    /// over the last run's states. A failed session run keeps the core's
    /// status; a prompt over a limit is `CAPACITY` and any other failure
    /// `INTERNAL`, as on the wire.
    pub fn warm(&self) -> Result<(), Error> {
        const WARM: &str = "warm";
        let wire = |e: RelationError| {
            let code = match e {
                RelationError::OverLimit { .. } => turbo::status::CAPACITY,
                _ => turbo::status::INTERNAL,
            };
            Error::new(code, format!("GLiREL warm: {e}"))
        };
        let prompt = self.prompt(WARM, &[WARM]).map_err(wire)?;
        let every = EverySession::new(&self.encoder);
        let passed = run(&every, &self.heads, prompt).map(drop);
        passed.map_err(|e| every.failed().unwrap_or_else(|| wire(e)))
    }

    /// One encoder pass and the entity-free heads over `text` and `labels`.
    pub fn pass<'a>(&self, text: &'a str, labels: &[&str]) -> Result<Pass<'a>, RelationError> {
        if labels.is_empty() {
            return Err(RelationError::NoLabels);
        }
        if labels.len() > MAX_LABELS {
            return Err(RelationError::OverLimit { limit: "max_labels", max: MAX_LABELS, got: labels.len() });
        }
        run(&self.encoder, &self.heads, self.prompt(text, labels)?)
    }

    pub fn pass_words<'a>(&self, words: Vec<Word<'a>>, labels: &[&str]) -> Result<Pass<'a>, RelationError> {
        if labels.is_empty() {
            return Err(RelationError::NoLabels);
        }
        if labels.len() > MAX_LABELS {
            return Err(RelationError::OverLimit { limit: "max_labels", max: MAX_LABELS, got: labels.len() });
        }
        let prompt = prompt::build_words(&self.tokenizer, &self.specials, labels, words)
            .ok_or_else(|| bad("a label with no subwords"))?;
        if prompt.words.len() > self.max_words {
            return Err(RelationError::OverLimit {
                limit: "glirel max_len",
                max: self.max_words,
                got: prompt.words.len(),
            });
        }
        run(&self.encoder, &self.heads, prompt)
    }

    /// Each pair's logit for each label, `[pairs][labels]`, for entities
    /// given as inclusive word ranges.
    pub fn logits(
        &self,
        pass: &Pass,
        entities: &[(usize, usize)],
        pairs: &[(usize, usize)],
    ) -> Result<Vec<f32>, RelationError> {
        let (n, h) = (pass.prompt.words.len(), self.heads.width);
        // A pass from other heads, or one whose rows do not fit its prompt.
        if pass.lstm.len() != n * h || pass.types.len() != pass.prompt.labels.len() * h || pass.types.is_empty() {
            return Err(bad("a pass that does not fit these heads"));
        }
        if entities.iter().any(|&(s, e)| s > e || e >= n)
            || pairs.iter().any(|&(a, b)| a >= entities.len() || b >= entities.len())
        {
            return Err(bad("an entity outside the words or a pair outside the entities"));
        }
        if let Some(logits) =
            self.heads.try_run_pairs(&pass.lstm, &pass.types, entities, pairs).map_err(RelationError::Scorer)?
        {
            return Ok(logits);
        }
        let (mut reps, mut logits) = (Vec::new(), Vec::new());
        self.heads.work.with(|scratch| {
            self.heads.entities_into(&pass.lstm, entities, scratch, &mut reps);
            self.heads.logits_into(&reps, pairs, &pass.types, scratch, &mut logits);
        });
        Ok(logits)
    }

    /// Relations as the reference predicts them: every ordered pair of
    /// distinct entities (inclusive word ranges), each label whose score is
    /// above `threshold`, pair by pair in the reference's order.
    pub fn extract(
        &self,
        text: &str,
        entities: &[(usize, usize)],
        labels: &[&str],
        threshold: f32,
    ) -> Result<Vec<Extracted>, RelationError> {
        if !(threshold.is_finite() && (0.0..=1.0).contains(&threshold)) {
            return Err(RelationError::BadThreshold { label: None, threshold: f64::from(threshold) });
        }
        if entities.len() > MAX_ENTITIES {
            return Err(RelationError::OverLimit { limit: "max_mentions", max: MAX_ENTITIES, got: entities.len() });
        }
        if labels.is_empty() {
            return Err(RelationError::NoLabels);
        }
        if labels.len() > MAX_LABELS {
            return Err(RelationError::OverLimit { limit: "max_labels", max: MAX_LABELS, got: labels.len() });
        }
        let prompt = self.prompt(text, labels)?;
        // Every entity checked before the pairs, which grow as its square.
        let n = prompt.words.len();
        if prompt.ids.len() > self.context_limit() {
            return Err(RelationError::OverLimit {
                limit: "encoder max_sequence",
                max: self.context_limit(),
                got: prompt.ids.len(),
            });
        }
        if entities.iter().any(|&(s, e)| s > e || e >= n) {
            return Err(bad("an entity outside the words"));
        }
        let pairs: Vec<(usize, usize)> = (0..entities.len())
            .flat_map(|a| (0..entities.len()).filter(move |&b| b != a).map(move |b| (a, b)))
            .collect();
        let logits = if self.heads.has_cuda() {
            let rows = encode_prompt_rows(&self.encoder, &prompt)?;
            self.heads
                .try_run_full(&rows, n, labels.len(), entities, &pairs)
                .map_err(RelationError::Scorer)?
                .expect("CUDA head present")
        } else {
            let pass = run(&self.encoder, &self.heads, prompt)?;
            self.logits(&pass, entities, &pairs)?
        };
        let m = labels.len();
        let mut out = Vec::new();
        for (p, &(head, tail)) in pairs.iter().enumerate() {
            for (label, &l) in logits[p * m..(p + 1) * m].iter().enumerate() {
                let score = sigmoid(l);
                if score > threshold {
                    out.push(Extracted { head, tail, label, score });
                }
            }
        }
        Ok(out)
    }
}

/// The most labels one pass reads, as the scorer reports to the annotator.
const MAX_LABELS: usize = 64;

/// The most entities `extract` pairs, and the most mentions the scorer
/// takes: every ordered pair of 512 is 261,632 pairs.
const MAX_ENTITIES: usize = 512;

use turbo::head::sigmoid;

fn encode_prompt_rows(encoder: &impl EncoderStates, prompt: &Prompt<'_>) -> Result<Vec<f32>, RelationError> {
    let c = encoder.config();
    let t = prompt.ids.len();
    if t > c.max_sequence {
        return Err(RelationError::OverLimit { limit: "encoder max_sequence", max: c.max_sequence, got: t });
    }
    if prompt.words.len() != prompt.word_first.len()
        || prompt.word_first.iter().flatten().chain(prompt.labels.iter().flatten()).any(|&p| p >= t)
    {
        return Err(bad("a word or label position past the input"));
    }
    // The rows the heads read: each word's first subword (a word with no
    // subwords reads a zero row, as the reference fills it), then each
    // label's two markers.
    let at: Vec<usize> =
        prompt.word_first.iter().flatten().copied().chain(prompt.labels.iter().flatten().copied()).collect();
    let mut data = Vec::new();
    encoder.states(&prompt.ids, &at, &mut data).map_err(RelationError::of_run)?;
    let e = c.hidden;
    let mut next = data.chunks_exact(e);
    let zero = vec![0.0; e];
    let mut rows = Vec::with_capacity((prompt.word_first.len() + 2 * prompt.labels.len()) * e);
    for p in prompt.word_first.iter().map(Some).chain(prompt.labels.iter().flatten().map(|_| None)) {
        let r = match p {
            Some(None) => &zero[..],
            _ => next.next().ok_or_else(|| bad("the encoder returned fewer rows than asked"))?,
        };
        rows.extend_from_slice(r);
    }
    Ok(rows)
}

/// The encoder and the entity-free heads over a built input. The parity
/// tests give inputs whose token ids are not a tokenizer's.
pub fn run<'a>(encoder: &impl EncoderStates, heads: &Heads, prompt: Prompt<'a>) -> Result<Pass<'a>, RelationError> {
    let rows = encode_prompt_rows(encoder, &prompt)?;
    let (n, m, h) = (prompt.words.len(), prompt.labels.len(), heads.width);
    if let Some((lstm, types)) = heads.try_run_pass(&rows, n, m).map_err(RelationError::Scorer)? {
        return Ok(Pass { prompt, lstm, types });
    }
    let (mut projected, mut lstm, mut types) = (Vec::new(), Vec::new(), Vec::new());
    heads.work.with(|scratch| {
        heads.project_into(&rows, n + 2 * m, scratch, &mut projected);
        heads.try_lstm_into(&projected[..n * h], n, scratch, &mut lstm).map_err(RelationError::Scorer)?;
        let means: Vec<f32> = projected[n * h..]
            .chunks_exact(2 * h)
            .flat_map(|pair| pair[..h].iter().zip(&pair[h..]).map(|(a, b)| (a + b) / 2.0))
            .collect();
        heads.types_into(&means, m, scratch, &mut types);
        Ok(())
    })?;
    Ok(Pass { prompt, lstm, types })
}

/// The inclusive word range of `span`: it starts where a word starts and
/// ends where a word ends. Anything else, part of a word included, is none.
pub fn words_of(words: &[Word], span: Span) -> Option<(usize, usize)> {
    let first = words.iter().position(|w| w.start == span.start as usize)?;
    let last = words.iter().position(|w| w.end == span.end as usize)?;
    (first <= last).then_some((first, last))
}

impl RelationScorer for GlirelRelations {
    fn execution(&self) -> Option<turbo_analysis::Execution> {
        GlirelRelations::execution(self).cloned()
    }

    fn model_ref(&self) -> Option<ModelRef> {
        Some(self.model.clone())
    }

    fn max_labels(&self) -> usize {
        MAX_LABELS
    }

    fn max_mentions(&self) -> usize {
        MAX_ENTITIES
    }

    fn score(
        &self,
        text: &str,
        mentions: &[Mention<'_>],
        pairs: &[(u32, u32)],
        labels: &[&str],
        out: &mut Vec<f32>,
    ) -> Result<(), RelationError> {
        if mentions.len() > MAX_ENTITIES {
            return Err(RelationError::OverLimit { limit: "max_mentions", max: MAX_ENTITIES, got: mentions.len() });
        }
        if pairs.iter().any(|&(h, t)| h as usize >= mentions.len() || t as usize >= mentions.len()) {
            return Err(bad("a pair outside the mentions"));
        }
        if labels.is_empty() {
            return Err(RelationError::NoLabels);
        }
        if labels.len() > MAX_LABELS {
            return Err(RelationError::OverLimit { limit: "max_labels", max: MAX_LABELS, got: labels.len() });
        }
        let prompt = self.prompt(text, labels)?;
        let at: Vec<Option<(usize, usize)>> = mentions.iter().map(|m| words_of(&prompt.words, m.span)).collect();
        // Only the mentions that are word runs become entities.
        let mut index = vec![usize::MAX; mentions.len()];
        let mut entities = Vec::new();
        for (i, a) in at.iter().enumerate() {
            if let Some(range) = a {
                index[i] = entities.len();
                entities.push(*range);
            }
        }
        let scored: Vec<(usize, usize)> = pairs
            .iter()
            .filter_map(|&(h, t)| {
                let (a, b) = (index[h as usize], index[t as usize]);
                (a != usize::MAX && b != usize::MAX).then_some((a, b))
            })
            .collect();
        let logits = if self.heads.has_cuda() {
            let rows = encode_prompt_rows(&self.encoder, &prompt)?;
            self.heads
                .try_run_full(&rows, prompt.words.len(), labels.len(), &entities, &scored)
                .map_err(RelationError::Scorer)?
                .expect("CUDA head present")
        } else {
            let pass = run(&self.encoder, &self.heads, prompt)?;
            self.logits(&pass, &entities, &scored)?
        };
        let m = labels.len();
        let mut next = logits.chunks_exact(m.max(1));
        for &(h, t) in pairs {
            if index[h as usize] == usize::MAX || index[t as usize] == usize::MAX {
                out.extend(std::iter::repeat_n(0.0, m));
            } else {
                out.extend(next.next().expect("one row per scored pair").iter().map(|&l| sigmoid(l)));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
