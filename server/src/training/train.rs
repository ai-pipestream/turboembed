//! TrainStaticModel: one training at a time, admitted after the request's
//! checks, then the bundle library's distillation (docs/static.md) into a
//! staging directory with each step streamed as progress, the seal that
//! verifies the bundle, and the move into the training directory under
//! the model's name, where the server loads and serves it. A training that
//! fails, or whose client goes away before the move, leaves nothing behind.

use std::fs;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::mpsc;
use tokio_stream::Stream;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;
use turbo_bundle::distill::from_base::{self, Options};
use turbo_bundle::distill::{self, Progress};

use super::{STAGING, blocking, check_name, describe::describe, invalid, plain, runtime, serving, teacher};
use crate::api::{
    Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_BUSY, TURBO_E_CAPACITY, TURBO_E_INTERNAL, TURBO_E_INVALID_STATE,
};
use crate::config::{Device, ModelConfig};
use crate::proto::training::train_static_model_update::Update;
use crate::proto::training::{
    RefusedTerm, StaticDtype, StaticModelQuality, TrainStage, TrainStaticModelProgress, TrainStaticModelRequest,
    TrainStaticModelUpdate, TrainedStaticModel,
};
use crate::state::{Loaded, MAX_SESSIONS_PER_MODEL, State};
use crate::vocabulary::{Store, Stored};

pub(crate) type UpdateStream = Pin<Box<dyn Stream<Item = Result<TrainStaticModelUpdate, Status>> + Send>>;

/// The most learned terms one training adds: each is a row through the
/// teacher.
pub(crate) const MAX_TERMS: usize = 1 << 18;

/// Model2Vec's defaults where the request leaves a field 0.
const DEFAULT_PCA_DIMS: u32 = 256;
const DEFAULT_SIF: f64 = 1e-4;
const DEFAULT_MAX_LENGTH: u32 = 512;
/// The made recipe's embed.max_seq (bundle/src/distill/from_base.rs).
const MAX_LENGTH: u32 = 8192;

/// Names each staging directory apart within one server.
static SEQ: AtomicU64 = AtomicU64::new(0);

/// What a training reaches beyond its request.
pub(crate) struct Job {
    pub(crate) state: Arc<State>,
    pub(crate) vocabulary: Option<Arc<Store>>,
    pub(crate) dir: PathBuf,
    pub(crate) publishing: Arc<Mutex<()>>,
}

/// The training slot, given back when dropped.
pub(super) struct Slot(Arc<AtomicBool>);

impl Slot {
    /// Takes the one slot, or refuses BUSY while another training has it.
    pub(super) fn take(training: Arc<AtomicBool>) -> Result<Slot, Status> {
        if training.swap(true, Ordering::AcqRel) {
            return Err(plain(Failure::new(TURBO_E_BUSY, 0, "another training is running; try again when it ends")));
        }
        Ok(Slot(training))
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// A request with its defaults filled in and its checks passed.
pub(super) struct Plan {
    pub(super) name: String,
    base: PathBuf,
    loaded_teacher: Arc<Loaded>,
    teacher_run: TeacherRun,
    options: Options,
    terms: Vec<String>,
    vocabulary: (String, String),
    sessions: u32,
}

impl Plan {
    /// The static vectors' width.
    pub(super) fn dims(&self) -> u32 {
        self.options.pca_dims
    }

    /// Puts a learned vocabulary's terms before the request's own, as a
    /// request naming the vocabulary would have them.
    /// Too many terms is refused at `field`. The count of the vocabulary's.
    pub(super) fn learned(&mut self, id: String, sha256: String, tsv: &[u8], field: u32) -> Result<usize, Status> {
        let mut terms = vocabulary_terms(tsv).map_err(|e| runtime(format!("vocabulary {id}: {e}")))?;
        let learned = terms.len();
        terms.append(&mut self.terms);
        check_terms(&terms, field)?;
        (self.terms, self.vocabulary) = (terms, (id, sha256));
        Ok(learned)
    }
}

type Tx = mpsc::Sender<Result<TrainStaticModelUpdate, Status>>;

/// Where a training's steps go, and whether anyone still waits for them.
pub(super) trait Watch {
    fn step(&self, p: TrainStaticModelProgress);
    fn gone(&self) -> bool;
}

impl Watch for Tx {
    fn step(&self, p: TrainStaticModelProgress) {
        let _ = self.blocking_send(Ok(update(p)));
    }

    fn gone(&self) -> bool {
        self.is_closed()
    }
}

/// A training adds at most [`MAX_TERMS`] learned terms.
fn check_terms(terms: &[String], field: u32) -> Result<(), Status> {
    if terms.len() > MAX_TERMS {
        return Err(plain(Failure::new(
            TURBO_E_CAPACITY,
            field,
            format!("{} learned terms is over the most one training adds, {MAX_TERMS}", terms.len()),
        )));
    }
    Ok(())
}

fn progress(stage: TrainStage) -> TrainStaticModelProgress {
    TrainStaticModelProgress { stage: stage as i32, ..Default::default() }
}

fn update(p: TrainStaticModelProgress) -> TrainStaticModelUpdate {
    TrainStaticModelUpdate { update: Some(Update::Progress(p)) }
}

/// A distillation step as the progress it is streamed as.
fn step(p: Progress) -> TrainStaticModelProgress {
    match p {
        Progress::Kept { kept, vocab_size, added, refused } => TrainStaticModelProgress {
            completed_items: kept as u64,
            total_items: vocab_size as u64,
            added_terms: added as u64,
            refused_terms: refused as u64,
            ..progress(TrainStage::Kept)
        },
        Progress::Embedded { done, total } => TrainStaticModelProgress {
            completed_items: done as u64,
            total_items: total as u64,
            ..progress(TrainStage::Embedding)
        },
        Progress::Reduced { pca_dims, explained_variance } => TrainStaticModelProgress {
            completed_items: pca_dims as u64,
            explained_variance,
            ..progress(TrainStage::Reduced)
        },
        Progress::Measured { base_top1, static_top1, similarity_spearman } => TrainStaticModelProgress {
            quality: Some(StaticModelQuality { base_top1, static_top1, similarity_spearman }),
            ..progress(TrainStage::Measured)
        },
    }
}

/// The single terms of a learned vocabulary (vocabulary/learn.rs), in its
/// order: the rows whose kind is `term`, after the `#` lines that open
/// the file and the column header. A `#` begins a line of the file's own
/// only before that header: after it a row is a term's, and a term may
/// start with `#`.
fn vocabulary_terms(tsv: &[u8]) -> Result<Vec<String>, String> {
    let text = std::str::from_utf8(tsv).map_err(|e| format!("the vocabulary is not UTF-8: {e}"))?;
    let mut rows = text.lines().skip_while(|l| l.starts_with('#'));
    if !rows.next().is_some_and(|h| h.starts_with("term\tkind\t")) {
        return Err("the vocabulary has no term\\tkind column header".into());
    }
    Ok(rows
        .filter_map(|r| r.split_once('\t'))
        .filter(|(_, rest)| rest.starts_with("term\t"))
        .map(|(t, _)| t.into())
        .collect())
}

/// The request's checks, its defaults, and the vocabulary's terms. A
/// refusal names the request's field, or `at` when the request is itself
/// a field of the message refused.
pub(super) fn plan(job: &Job, r: TrainStaticModelRequest, at: Option<u32>) -> Result<Plan, Status> {
    let at = |field: u32| at.unwrap_or(field);
    let invalid = |field: u32, m: String| invalid(at(field), m);
    let failed = |code: i32, field: u32, m: String| plain(Failure::new(code, at(field), m));
    check_name(at(1), &r.name)?;
    if job.dir.join(&r.name).exists() {
        return Err(failed(TURBO_E_INVALID_STATE, 1, format!("static model {} already exists", r.name)));
    }
    if job.state.peek(&r.name).is_ok() {
        return Err(invalid(1, format!("a model named {} is already served", r.name)));
    }
    let served = job.state.peek(&r.teacher).map_err(|f| plain(Failure { field: at(2), ..f }))?.0;
    let (t, base) = teacher(&served).ok_or_else(|| {
        invalid(2, format!("model {} is not a loaded encoder a static model is distilled from", r.teacher))
    })?;
    let loaded_teacher = served.loaded.get().cloned().ok_or_else(|| invalid(2, "teacher is not loaded".into()))?;
    let device = loaded_teacher.device;
    let rt = job.state.runtime().map_err(plain)?;
    let info = rt.device_info(device).map_err(plain)?;
    let exact = rt.capability(device, turbo::TURBO_TASK_EMBED, turbo::TURBO_PRECISION_EXACT).map_err(plain)?;
    let teacher_run = teacher_run(device, info.kind, exact.status);
    let pca_dims = if r.pca_dims == 0 { DEFAULT_PCA_DIMS.min(t.hidden) } else { r.pca_dims };
    if pca_dims > t.hidden || pca_dims >= t.vocab_size {
        return Err(invalid(
            3,
            format!("pca_dims {pca_dims}: at most the teacher's width {} and under its vocabulary", t.hidden),
        ));
    }
    let max_length = if r.max_length == 0 { DEFAULT_MAX_LENGTH } else { r.max_length };
    if max_length > MAX_LENGTH {
        return Err(invalid(6, format!("max_length {max_length} is over {MAX_LENGTH}, a static model's max_seq")));
    }
    let sif_coefficient = if r.sif_coefficient == 0.0 { DEFAULT_SIF } else { r.sif_coefficient };
    if !(sif_coefficient > 0.0 && sif_coefficient < 1.0) {
        return Err(invalid(4, format!("sif_coefficient {sif_coefficient} is not in (0, 1)")));
    }
    let dtype = match StaticDtype::try_from(r.dtype) {
        Ok(StaticDtype::Unspecified | StaticDtype::F32) => "F32",
        Ok(StaticDtype::F16) => "F16",
        Err(_) => return Err(invalid(5, format!("dtype {}: not a StaticDtype", r.dtype))),
    };
    let sessions = r.sessions.max(1);
    if sessions > MAX_SESSIONS_PER_MODEL {
        return Err(failed(
            TURBO_E_CAPACITY,
            10,
            format!("sessions {sessions} is over max_sessions_per_model {MAX_SESSIONS_PER_MODEL}"),
        ));
    }
    let (mut terms, mut vocabulary) = (Vec::new(), (String::new(), String::new()));
    if !r.vocabulary_artifact_id.is_empty() {
        let id = &r.vocabulary_artifact_id;
        let store = job.vocabulary.as_ref().ok_or_else(|| {
            failed(TURBO_E_INVALID_STATE, 7, "no vocabulary store: start the server with --vocabulary-dir".into())
        })?;
        let not_found = || failed(TURBO_E_BUNDLE_NOT_FOUND, 7, format!("no learned vocabulary {id:?} in the store"));
        let Some(Stored::Vocabulary(d, bytes)) = store.read(id).map_err(runtime)? else { return Err(not_found()) };
        terms = vocabulary_terms(&bytes).map_err(|e| invalid(7, format!("vocabulary {id}: {e}")))?;
        vocabulary = (d.artifact_id, d.sha256);
    }
    terms.extend(r.terms);
    check_terms(&terms, at(8))?;
    let options = Options {
        id: r.name.clone(),
        revision: if r.revision.is_empty() { "1".into() } else { r.revision },
        pca_dims,
        sif_coefficient,
        dtype: dtype.into(),
        max_length,
    };
    Ok(Plan { name: r.name, base, loaded_teacher, teacher_run, options, terms, vocabulary, sessions })
}

/// Checks and admits the request, then streams the training. Every
/// refusal before the first message is the call's own status.
pub(super) async fn start(
    job: Job,
    req: TrainStaticModelRequest,
    training: Arc<AtomicBool>,
) -> Result<UpdateStream, Status> {
    // The checks first, so a bad request is refused for what it is even
    // while another training runs; the name is checked again when the
    // model is published.
    let job = Arc::new(job);
    let j = job.clone();
    let plan = blocking(move || plan(&j, req, None)).await?;
    let slot = Slot::take(training)?;
    let (tx, rx) = mpsc::channel(16);
    let _ = tx.send(Ok(update(progress(TrainStage::Admitted)))).await;
    let staging = staging(&job.dir, &plan.name);
    tokio::spawn(async move {
        let (t, s) = (tx.clone(), staging.clone());
        // A panic in the distillation is the stream's INTERNAL status, not
        // a stream that just ends.
        let out = match tokio::task::spawn_blocking(move || run(&job, &plan, &s, &t)).await {
            Ok(out) => out,
            Err(e) => Err(plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the training's task failed: {e}")))),
        };
        let _ = tokio::task::spawn_blocking(move || fs::remove_dir_all(staging)).await;
        // The slot is free once the staging is gone, before the last
        // message, so a client that has it can start the next training.
        drop(slot);
        let last = out.map(|trained| TrainStaticModelUpdate { update: Some(Update::Trained(trained)) });
        let _ = tx.send(last).await;
    });
    Ok(Box::pin(ReceiverStream::new(rx)))
}

/// A staging directory for a training of `name`, not yet made.
pub(super) fn staging(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{STAGING}{name}-{}", SEQ.fetch_add(1, Ordering::Relaxed)))
}

/// Where the teacher's entries are embedded. Distillation runs at
/// PRECISION_EXACT (F32 throughout). A teacher served on a device that
/// cannot compute EXACT (an NPU runs a compiled graph in the dtype its IR
/// fixed) is distilled from its bundle on the CPU, decided here before
/// admission and never as a retry after a device refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TeacherRun {
    /// The loaded teacher, on the device it is served on; an accelerator's
    /// every batch must report a device encode on that runtime index.
    Loaded { require_accelerator: Option<u32> },
    /// A fresh CPU load of the teacher's bundle.
    Cpu,
}

pub(super) fn teacher_run(device: u32, kind: u32, exact: u32) -> TeacherRun {
    if kind == turbo::TURBO_DEVICE_CPU {
        TeacherRun::Loaded { require_accelerator: None }
    } else if exact == turbo::backend::TURBO_CAP_UNSUPPORTED {
        TeacherRun::Cpu
    } else {
        TeacherRun::Loaded { require_accelerator: Some(device) }
    }
}

/// The CPU's runtime index: a static model runs on the CPU backend.
fn cpu(state: &State) -> Result<u32, Status> {
    let rt = state.runtime().map_err(plain)?;
    (0..)
        .map_while(|i| rt.device_info(i).ok().map(|d| (i, d)))
        .find(|(_, d)| d.kind == turbo::TURBO_DEVICE_CPU)
        .map(|(i, _)| i)
        .ok_or_else(|| runtime("the runtime lists no CPU"))
}

/// Distils, seals, moves and serves the model. The client going away is
/// seen between steps: before the move, the training stops there.
pub(super) fn run(job: &Job, plan: &Plan, staging: &Path, tx: &dyn Watch) -> Result<TrainedStaticModel, Status> {
    let gone = || if tx.gone() { Err(runtime("the client cancelled the training")) } else { Ok(()) };
    let fail = |what: &'static str| move |e: String| runtime(format!("{what}: {e}"));
    let mut recipe =
        from_base::recipe(&plan.base, &plan.options, &staging.join("work")).map_err(fail("the static recipe"))?;
    let bundle = staging.join("bundle");
    let observe = &mut |p| tx.step(step(p));
    let staged = match plan.teacher_run {
        TeacherRun::Loaded { require_accelerator } => distill::stage_with_teacher(
            &recipe,
            &plan.base,
            &bundle,
            &plan.terms,
            observe,
            plan.loaded_teacher.model.handle(),
            require_accelerator,
        ),
        TeacherRun::Cpu => distill::stage_with(&recipe, &plan.base, &bundle, &plan.terms, observe),
    }
    .map_err(fail("distillation"))?;
    gone()?;
    distill::seal(&mut recipe, &bundle).map_err(fail("sealing"))?;
    tx.step(progress(TrainStage::Sealed));
    let config = ModelConfig {
        bundle: job.dir.join(&plan.name).to_string_lossy().into_owned(),
        name: Some(plan.name.clone()),
        device: Device::Index(cpu(&job.state)?),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: plan.sessions,
    };
    let dest = PathBuf::from(&config.bundle);
    // Published whole under the lock: moved, registered, loaded and
    // described, or none of it. A delete waits for the lock, so it never
    // removes a bundle that is loading.
    let model = {
        let _one = job.publishing.lock().unwrap_or_else(|e| e.into_inner());
        gone()?;
        if dest.exists() {
            return Err(plain(Failure::new(
                TURBO_E_INVALID_STATE,
                1,
                format!("static model {} already exists", plan.name),
            )));
        }
        let registered = job.state.add(plan.name.clone(), config).map_err(|f| plain(Failure { field: 1, ..f }))?;
        let published = fs::rename(&bundle, &dest)
            .map_err(|e| runtime(format!("{}: {e}", dest.display())))
            .and_then(|()| job.state.load_one(&registered).map_err(|e| e.to_status()))
            .and_then(|()| {
                let served = serving(&job.state, &plan.name, &dest).is_some();
                describe(&dest, &plan.name, served).map_err(runtime)
            })
            .and_then(|m| if m.verified { Ok(m) } else { Err(runtime(format!("{}: {}", dest.display(), m.problem))) });
        if published.is_err() {
            let _ = job.state.remove_if(&registered);
            let _ = fs::remove_dir_all(&dest);
        }
        published?
    };
    tx.step(progress(TrainStage::Loaded));
    Ok(TrainedStaticModel {
        model: Some(model),
        added_terms: staged.added,
        refused_terms: staged
            .refused
            .into_iter()
            .map(|(term, r)| RefusedTerm { term, reason: format!("{r:?}").to_ascii_uppercase() })
            .collect(),
        vocabulary_artifact_id: plan.vocabulary.0.clone(),
        vocabulary_sha256: plan.vocabulary.1.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::{TeacherRun, teacher_run, vocabulary_terms};
    use crate::proto::vocabulary::LearnVocabularyHeader;
    use crate::vocabulary::{Learner, Options};
    use turbo::backend::{TURBO_CAP_EXPERIMENTAL, TURBO_CAP_SUPPORTED, TURBO_CAP_UNSUPPORTED};
    use turbo::{TURBO_DEVICE_CPU, TURBO_DEVICE_GPU, TURBO_DEVICE_NPU};

    /// What the learner writes for `docs` and `seeds`, with word pairs.
    fn learned(docs: &[&str], seeds: &[&str]) -> Vec<u8> {
        let header = LearnVocabularyHeader {
            min_term_frequency: 1,
            lowercase: true,
            include_ngrams: true,
            min_ngram_size: 2,
            max_ngram_size: 2,
            min_pmi: -100.0,
            language: "en".into(),
            ..Default::default()
        };
        let mut learner = Learner::new(Options::new(&header, 5).unwrap());
        docs.iter().for_each(|d| learner.add(d));
        learner.finish(&seeds.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>()).bytes
    }

    /// A seed is kept whatever it begins with, so a learned term may start
    /// with `#`. The static model takes every term row of the artifact in its
    /// order, such a term among them, and no row of a word pair.
    #[test]
    fn a_learned_term_that_starts_with_a_hash_is_one_of_the_vocabulary_s_terms() {
        let tsv = learned(&["apple pie and apple tart"], &["#hashtag", "#1", "sky blue"]);
        let text = std::str::from_utf8(&tsv).unwrap();
        assert!(text.starts_with("# turbo-vocabulary 1\n# language=en\t"), "{text}");
        assert!(text.contains("\n#hashtag\tterm\t") && text.contains("\nsky blue\tngram\t"), "{text}");
        assert_eq!(vocabulary_terms(&tsv).unwrap(), ["apple", "and", "pie", "tart", "#1", "#hashtag"]);
        // The lines before the column header are still the file's own,
        // and a file with no header is still refused.
        assert_eq!(
            vocabulary_terms(b"# a\n# b\nterm\tkind\ttf\n#x\tterm\t1\n#y\tngram\t1\nz\tterm\t1\n").unwrap(),
            ["#x", "z"]
        );
        assert!(vocabulary_terms(b"# turbo-vocabulary 1\n#x\tterm\t1\n").is_err());
    }

    #[test]
    fn a_teacher_on_a_device_without_exact_distils_on_the_cpu() {
        // The NPU backend reports EXACT unsupported; reusing its loaded
        // model would refuse every F32 session and fail the training.
        assert_eq!(teacher_run(3, TURBO_DEVICE_NPU, TURBO_CAP_UNSUPPORTED), TeacherRun::Cpu);
    }

    #[test]
    fn an_exact_capable_accelerator_teacher_is_reused_and_guarded() {
        for cap in [TURBO_CAP_EXPERIMENTAL, TURBO_CAP_SUPPORTED] {
            assert_eq!(teacher_run(1, TURBO_DEVICE_GPU, cap), TeacherRun::Loaded { require_accelerator: Some(1) });
        }
    }

    #[test]
    fn a_cpu_teacher_is_reused_without_a_device_guard() {
        assert_eq!(
            teacher_run(0, TURBO_DEVICE_CPU, TURBO_CAP_SUPPORTED),
            TeacherRun::Loaded { require_accelerator: None }
        );
    }
}
