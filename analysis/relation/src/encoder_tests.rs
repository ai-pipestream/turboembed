use super::*;
use turbo_scratch::Scratch;

#[test]
fn checked_relation_encoder_uses_verified_snapshot() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-relation-snapshot-{}", std::process::id())));
    let dir = scratch.join("bundle");
    let fixture = Bundle::open(&source).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    for file in &fixture.manifest.files {
        let destination = dir.join(&file.path);
        std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
        std::fs::copy(source.join(&file.path), destination).unwrap();
    }
    std::fs::copy(source.join("manifest.json"), dir.join("manifest.json")).unwrap();
    let options = EncoderOptions { device: Device::Cpu, ..Default::default() };
    let reference = DebertaEncoder::open_status(&dir, &options).unwrap();
    let native = scratch.join("encoder");
    let weights = std::fs::read(dir.join("weights/model.safetensors")).unwrap();
    let provenance = ("turboembed/tiny-deberta", "1".repeat(40), "Apache-2.0");
    turbo_bundle::deberta::write_package(
        reference.config().clone(),
        &weights,
        "",
        (provenance.0, &provenance.1, provenance.2),
        &native,
    )
    .unwrap();
    let (_, bundle, verified) = prepare_core_bundle(&native, &dir, None).unwrap();
    assert!(verified.is_some());
    std::fs::remove_file(dir.join("manifest.json")).unwrap();
    std::fs::remove_file(dir.join("weights/model.safetensors")).unwrap();
    let loaded = DebertaEncoder::open_bundle(&bundle, verified, &options).unwrap();
    let (mut expected, mut actual) = (Vec::new(), Vec::new());
    reference.states(&[1, 2], &[0, 1], &mut expected).unwrap();
    loaded.states(&[1, 2], &[0, 1], &mut actual).unwrap();
    assert!(!expected.is_empty());
    assert_eq!(actual, expected);
}

/// Two sessions on one core bundle (#2915): a call encodes while the
/// first session is held, and reads what the first session reads.
#[test]
fn a_second_session_encodes_while_the_first_is_held() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
    let options = EncoderOptions { device: Device::Cpu, cpu_threads: 1, ..Default::default() };
    let mut encoder = DebertaEncoder::open_status(&dir, &options).unwrap();
    let (ids, at) = ([101u32, 2023, 2003, 102], [0usize, 2]);
    let mut alone = Vec::new();
    encoder.states(&ids, &at, &mut alone).unwrap();
    assert_eq!(encoder.session_statuses().len(), 1);
    encoder.open_sessions(2).unwrap();
    assert_eq!(encoder.session_statuses().len(), 2);

    let DebertaEncoder::Table(table) = &encoder else { panic!("a core bundle") };
    let (inside, is_inside) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let beside = std::thread::scope(|scope| {
        scope.spawn(move || {
            table.runs.with_run(|_| {
                inside.send(()).unwrap();
                released.recv().unwrap();
            })
        });
        is_inside.recv().unwrap();
        assert_eq!(encoder.session_status(), Some(SessionRunStatus { active: true, poisoned: false }));
        let (done, is_done) = std::sync::mpsc::channel();
        let encoder = &encoder;
        scope.spawn(move || {
            let mut beside = Vec::new();
            encoder.states(&ids, &at, &mut beside).unwrap();
            done.send(beside).unwrap();
        });
        // A call that waits for the held session fails here, not hangs.
        let beside = is_done.recv_timeout(std::time::Duration::from_secs(120));
        release.send(()).unwrap();
        beside.expect("the second session is idle")
    });
    assert_eq!(beside, alone);
    assert!(encoder.session_statuses().iter().all(|s| !s.active && !s.poisoned));
}

/// `max_seq` below the bundle's is the session's longest row. Over the
/// bundle's is refused. A relation session stays one row when
/// `max_batch` is larger: the server refuses that request before load.
#[test]
fn a_lower_max_seq_is_the_session_and_over_the_bundle_is_refused() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
    let over = EncoderOptions { max_seq: 129, device: Device::Cpu, cpu_threads: 1, ..Default::default() };
    let Err(e) = DebertaEncoder::open_status(&dir, &over) else { panic!("max_seq over the bundle") };
    assert_eq!((e.code, e.field), (turbo::status::UNSUPPORTED_OPTION, 2), "{e}");
    assert!(e.message.contains("max_seq 129 is over the model's 128"), "{e}");

    let lower = EncoderOptions { max_batch: 4, max_seq: 16, device: Device::Cpu, cpu_threads: 1, ..Default::default() };
    let mut encoder = DebertaEncoder::open_status(&dir, &lower).unwrap();
    assert_eq!(encoder.config().max_sequence, 16);
    assert_eq!(encoder.model_max_seq(), 128);
    encoder.open_sessions(2).unwrap();
    assert_eq!(encoder.session_statuses().len(), 2);
    let mut out = Vec::new();
    encoder.states(&[101, 2003, 102], &[0, 2], &mut out).unwrap();
    assert_eq!(out.len(), 2 * encoder.config().hidden);
    let too_long = vec![101u32; 17];
    let err = encoder.states(&too_long, &[0], &mut out).unwrap_err();
    assert!(err.detail.contains("17 tokens over max_seq 16"), "{err}");
}

/// A row of exactly `max_sequence` is accepted. One token past it is
/// refused before the empty-position return, so that input is not a
/// success and the caller's buffer stays. The CPU encoder refuses the
/// same input through its own sequence check.
#[test]
fn over_long_ids_with_no_positions_are_refused() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
    let options = EncoderOptions { max_seq: 16, device: Device::Cpu, cpu_threads: 1, ..Default::default() };
    let encoder = DebertaEncoder::open_status(&dir, &options).unwrap();
    let exact = vec![101u32; 16];
    let mut out = Vec::new();
    encoder.states(&exact, &[15], &mut out).unwrap();
    assert_eq!(out.len(), encoder.config().hidden);
    let before = match &encoder {
        DebertaEncoder::Table(t) => t.runs.with_run(|run| (run.rows.len(), run.ranges.clone())),
        DebertaEncoder::Cpu(_) => panic!("a core bundle"),
    };

    let mut kept = vec![3.5f32, 4.5];
    let too_long = vec![101u32; 17];
    let err = encoder.states(&too_long, &[], &mut kept).unwrap_err();
    assert!(err.detail.contains("17 tokens over max_seq 16"), "{err}");
    assert_eq!(kept, vec![3.5, 4.5], "a refusal leaves the caller's buffer");
    let after = match &encoder {
        DebertaEncoder::Table(t) => t.runs.with_run(|run| (run.rows.len(), run.ranges.clone())),
        DebertaEncoder::Cpu(_) => panic!("a core bundle"),
    };
    assert_eq!(after, before, "the run stays");

    let mut again = Vec::new();
    encoder.states(&[101, 2003, 102], &[0, 2], &mut again).unwrap();
    let fresh = DebertaEncoder::open_status(&dir, &options).unwrap();
    let mut alone = Vec::new();
    fresh.states(&[101, 2003, 102], &[0, 2], &mut alone).unwrap();
    assert_eq!(again, alone, "a valid call after a refusal matches a fresh encoder");

    let cpu = DebertaEncoder::open_cpu(&dir).unwrap();
    let limit = cpu.config().max_sequence;
    assert_eq!(limit, 128);
    let mut cpu_kept = vec![1.0f32];
    let cpu_long = vec![101u32; limit + 1];
    let cpu_err = cpu.states(&cpu_long, &[], &mut cpu_kept).unwrap_err();
    assert!(cpu_err.detail.contains("max_sequence"), "{cpu_err}");
    assert_eq!(cpu_kept, vec![1.0], "the CPU refusal leaves the caller's buffer");
    let cpu_exact = vec![101u32; limit];
    cpu.states(&cpu_exact, &[], &mut cpu_kept).unwrap();
    assert!(cpu_kept.is_empty(), "a full CPU row with no positions yields no states");
}

/// A gate with no leave to give: every ask is refused with `code`.
struct Shut(i32);

impl RunGate for Shut {
    fn admit(&self) -> Result<Box<dyn turbo_analysis_embed::encoder::Admitted + '_>, Error> {
        Err(Error::new(self.0, "the bulk queue is full"))
    }
}

/// A run the gate refuses with `BUSY` is refused for now, through the
/// scorer's error to the annotator's, where a server may pass it on. Any
/// other refusal is a failure. Neither changes the caller's buffer.
#[test]
fn a_run_the_gate_refuses_for_now_is_busy_up_to_the_annotator() {
    use crate::RelationError;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
    let options = EncoderOptions { device: Device::Cpu, cpu_threads: 1, ..Default::default() };
    let refused = |code: i32| {
        let mut encoder = DebertaEncoder::open_status(&dir, &options).unwrap();
        encoder.set_run_gate(std::sync::Arc::new(Shut(code)));
        let mut kept = vec![3.5f32];
        let failure = encoder.states(&[101, 2003, 102], &[0, 2], &mut kept).unwrap_err();
        assert_eq!(kept, [3.5], "a refusal leaves the caller's buffer");
        assert_eq!(failure.detail, "DeBERTa encoder bundle: no session for the run: the bulk queue is full");
        failure
    };
    const ID: &str = "turbo:zero-shot-relations";

    let busy = refused(turbo::status::BUSY);
    assert!(busy.busy);
    let scorer = RelationError::of_run(busy);
    assert!(matches!(&scorer, RelationError::Busy(detail) if detail.ends_with("the bulk queue is full")), "{scorer}");
    assert_eq!(scorer.into_error(ID), turbo_analysis::Error::Busy { annotator: ID });

    let ended = refused(turbo::status::INVALID_STATE);
    assert!(!ended.busy);
    let scorer = RelationError::of_run(ended);
    assert!(matches!(scorer, RelationError::Scorer(_)), "{scorer}");
    let detail = "the scorer failed: DeBERTa encoder bundle: no session for the run: the bulk queue is full".to_owned();
    assert_eq!(scorer.into_error(ID), turbo_analysis::Error::Annotator { annotator: ID, detail });
    let over = RelationError::OverLimit { limit: "max_pairs", max: 4, got: 5 };
    assert_eq!(over.into_error(ID), turbo_analysis::Error::over_limit(ID, "max_pairs", 4, 5));
}
