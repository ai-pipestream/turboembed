//! Training preparation: where a teacher runs, the terms a learned
//! vocabulary gives a static model, and the request's checked plan, which
//! is made here on the tiny BERT bundle without a training being run.

use std::path::Path;
use std::sync::Arc;

use turbo::backend::{TURBO_CAP_EXPERIMENTAL, TURBO_CAP_SUPPORTED, TURBO_CAP_UNSUPPORTED};
use turbo::{TURBO_DEVICE_CPU, TURBO_DEVICE_GPU, TURBO_DEVICE_NPU};
use turbo_scratch::Scratch;

use super::{Job, TeacherRun, plan, teacher_run, vocabulary_terms};
use crate::api::Runtime;
use crate::config::{Device, ModelConfig};
use crate::proto::training::TrainStaticModelRequest;
use crate::proto::vocabulary::{LearnVocabularyHeader, VocabularyArtifactDescriptor};
use crate::state::State;
use crate::vocabulary::{Learner, Options, Store};

const TEACHER: &str = "tiny-bert-bundle";

/// The terms of [`learned`]'s artifact, in its order: by count, then by
/// name, the seeds no document has last.
const LEARNED: [&str; 6] = ["apple", "and", "pie", "tart", "#1", "#hashtag"];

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
    assert_eq!(teacher_run(0, TURBO_DEVICE_CPU, TURBO_CAP_SUPPORTED), TeacherRun::Loaded { require_accelerator: None });
}

/// What the learner writes for one document and three seeds, two of them
/// terms that start with `#` and one a word pair.
fn learned() -> Vec<u8> {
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
    learner.add("apple pie and apple tart");
    learner.finish(&["#hashtag".to_owned(), "#1".to_owned(), "sky blue".to_owned()]).bytes
}

/// A seed is kept whatever it begins with, so a learned term may start
/// with `#`. The static model takes every term row of the artifact in its
/// order, such a term among them, and no row of a word pair.
#[test]
fn a_learned_term_that_starts_with_a_hash_is_one_of_the_vocabulary_s_terms() {
    let tsv = learned();
    let text = std::str::from_utf8(&tsv).unwrap();
    assert!(text.starts_with("# turbo-vocabulary 1\n# language=en\t"), "{text}");
    assert!(text.contains("\n#hashtag\tterm\t") && text.contains("\nsky blue\tngram\t"), "{text}");
    assert_eq!(vocabulary_terms(&tsv).unwrap(), LEARNED);
}

/// The lines before the column header are the file's own, however many
/// there are, and each begins with `#`. After the header every row is
/// read, and a row is a term's by its kind alone.
#[test]
fn only_the_hash_lines_before_the_column_header_are_skipped() {
    let rows = "#x\tterm\t1\n#y\tngram\t1\nz\tterm\t1\n#w\ttermx\t1\nv\tterm\n";
    for before in ["", "# a\n", "# a\n# b\n", "# a\n# b\n# c\n", "#\n#\n#\n#\n"] {
        let tsv = format!("{before}term\tkind\ttf\n{rows}");
        assert_eq!(vocabulary_terms(tsv.as_bytes()).unwrap(), ["#x", "z"], "{before:?}");
    }
    // A file that ends its lines with a carriage return and a line feed.
    assert_eq!(
        vocabulary_terms(b"# a\r\nterm\tkind\ttf\r\n#x\tterm\t1\r\napple\tterm\t2\r\n").unwrap(),
        ["#x", "apple"]
    );
    // A header and no rows is a vocabulary of no terms.
    assert_eq!(vocabulary_terms(b"# a\nterm\tkind\ttf\n").unwrap(), [""; 0]);
}

/// A file is refused when the first line that does not begin with `#` is
/// not the column header: no header, a row before it, a header cut
/// short, or bytes that are not UTF-8.
#[test]
fn a_vocabulary_without_its_column_header_where_it_belongs_is_refused() {
    let refused: [&[u8]; 8] = [
        b"",
        b"# turbo-vocabulary 1\n",
        b"# turbo-vocabulary 1\n#x\tterm\t1\n",
        b"apple\tterm\t1\nterm\tkind\ttf\n#x\tterm\t1\n",
        b"# a\napple\tterm\t1\nterm\tkind\ttf\n#x\tterm\t1\n",
        b"# a\n\nterm\tkind\ttf\n#x\tterm\t1\n",
        b"# a\nterm\tkind\n#x\tterm\t1\n",
        b"# a\nterm\tkind\ttf\n\xff\xfe\tterm\t1\n",
    ];
    for tsv in refused {
        assert!(vocabulary_terms(tsv).is_err(), "{:?}", String::from_utf8_lossy(tsv));
    }
}

/// What a training is prepared in: the tiny BERT loaded on the CPU as the
/// teacher, and a vocabulary store, under `dir`.
fn job(dir: &Path) -> Job {
    let rt = Runtime::create().unwrap();
    let cpu = (0..16).find(|&i| rt.device_info(i).map(|d| d.kind == TURBO_DEVICE_CPU).unwrap_or(false)).expect("a CPU");
    let teacher = ModelConfig {
        bundle: Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(TEACHER).to_str().unwrap().into(),
        name: None,
        device: Device::Index(cpu),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let state = State::new(vec![TEACHER.into()], vec![teacher]);
    state.load().unwrap();
    Job {
        state: Arc::new(state),
        vocabulary: Some(Arc::new(Store::open(&dir.join("vocabulary")).unwrap())),
        dir: dir.join("training"),
        publishing: Arc::default(),
    }
}

fn request(name: &str, terms: &[&str]) -> TrainStaticModelRequest {
    TrainStaticModelRequest {
        name: name.into(),
        teacher: TEACHER.into(),
        pca_dims: 16,
        max_length: 32,
        terms: terms.iter().map(|t| (*t).to_owned()).collect(),
        ..Default::default()
    }
}

fn scratch(name: &str) -> Scratch {
    Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-train-plan-{name}-{}", std::process::id())))
}

/// A request that names a stored vocabulary is planned with every term
/// of the vocabulary, those that start with `#` among them, in the
/// artifact's order and before the request's own. No training runs.
#[test]
fn a_plan_takes_the_stored_vocabulary_s_terms_in_its_order_before_the_request_s() {
    let dir = scratch("stored");
    let job = job(&dir);
    let tsv = learned();
    let sha256 = turbo_maxent::sha256(&tsv).to_hex();
    let descriptor = VocabularyArtifactDescriptor {
        artifact_id: "vocab-of-hash-terms".into(),
        language: "en".into(),
        documents: 1,
        tokens: 5,
        term_count: LEARNED.len() as u64,
        ngram_count: 1,
        byte_size: tsv.len() as u64,
        sha256: sha256.clone(),
        seed_dictionary_artifact_id: String::new(),
    };
    job.vocabulary.as_ref().unwrap().put_vocabulary(descriptor, &tsv).unwrap();

    let named = TrainStaticModelRequest {
        vocabulary_artifact_id: "vocab-of-hash-terms".into(),
        ..request("with-hash-terms", &["zebra", "#mine"])
    };
    let planned = plan(&job, named, None).unwrap_or_else(|s| panic!("{s:?}"));
    assert_eq!(planned.terms, [&LEARNED[..], &["zebra", "#mine"]].concat());
    assert_eq!(planned.vocabulary, ("vocab-of-hash-terms".to_owned(), sha256));
    assert!(!job.dir.exists(), "planning starts no training");
}

/// A corpus training learns its vocabulary and then hands it to the
/// plan: the same terms, in the same order, before the request's own,
/// and the count of them.
#[test]
fn a_plan_handed_a_learned_vocabulary_takes_its_terms_in_its_order_before_the_request_s() {
    let dir = scratch("handed");
    let job = job(&dir);
    let mut planned =
        plan(&job, request("handed-hash-terms", &["zebra", "#mine"]), None).unwrap_or_else(|s| panic!("{s:?}"));
    assert_eq!(planned.terms, ["zebra", "#mine"]);
    assert_eq!(planned.vocabulary, (String::new(), String::new()));

    let count =
        planned.learned("vocab-learned".into(), "its-sha256".into(), &learned(), 2).unwrap_or_else(|s| panic!("{s:?}"));
    assert_eq!(count, LEARNED.len());
    assert_eq!(planned.terms, [&LEARNED[..], &["zebra", "#mine"]].concat());
    assert_eq!(planned.vocabulary, ("vocab-learned".to_owned(), "its-sha256".to_owned()));
    assert!(!job.dir.exists(), "planning starts no training");
}
