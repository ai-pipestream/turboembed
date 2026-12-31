//! The warming pass on the tiny DeBERTa-v2 bundle of testdata through the
//! CPU backend, under the GLiNER2 heads fixture: the encoder runs once on
//! each session with the rows a call reads and never again, and a failed
//! run's status is what the pass returns.

use std::path::{Path, PathBuf};

use turbo::safetensors::File;
use turbo::sentencepiece::SentencePiece;
use turbo::status::{DEVICE_UNAVAILABLE, Error};
use turbo_analysis::ModelRef;
use turbo_analysis_embed::encoder::test_frames::with_frames;

use crate::encoder::{Admitted, DebertaEncoder, Device, EncoderOptions, EncoderStates, RunGate};
use crate::gliner2::Gliner2Relations;
use crate::gliner2::heads::Heads;
use crate::gliner2::prompt::Specials;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The encoder with `sessions` sessions, its runs failing from the
/// `fault.0`-th one on with the status `fault.1`.
fn encoder(sessions: u32, fault: Option<(usize, i32)>) -> DebertaEncoder {
    let options = EncoderOptions { device: Device::Cpu, cpu_threads: 1, ..Default::default() };
    let mut encoder = DebertaEncoder::open_status(&root().join("testdata/tiny-deberta-bundle"), &options).unwrap();
    encoder.open_sessions(sessions).unwrap();
    let DebertaEncoder::Table(t) = &encoder else { panic!("a core bundle") };
    if fault.is_some() {
        t.fault.set(fault);
    }
    encoder
}

fn model(sessions: u32, fault: Option<(usize, i32)>) -> Gliner2Relations {
    let bytes = std::fs::read(root().join("analysis/relation/tests/fixtures/gliner2/reduced.safetensors")).unwrap();
    let heads = Heads::load(&File::parse("GLiNER2 heads", &bytes).unwrap(), 32, 8).unwrap();
    let spm = std::fs::read(root().join("testdata/sentencepiece/unigram-identity.model")).unwrap();
    let specials = Specials { sep_struct: 12, sep_text: 13, p: 14, r: 15 };
    let id = ModelRef { id: "fixture/gliner2".into(), revision: "2".repeat(40), sha256: String::new() };
    Gliner2Relations::new(encoder(sessions, fault), heads, SentencePiece::parse(&spm).unwrap(), specials, id).unwrap()
}

#[test]
fn a_warm_run_reads_the_states_a_call_reads() {
    let e = encoder(2, None);
    let (ids, at) = ([101, 2023, 2003, 102], [0, 2, 3]);
    let (mut warmed, mut called) = (Vec::new(), Vec::new());
    e.warm(&ids, &at, &mut warmed).unwrap();
    e.states(&ids, &at, &mut called).unwrap();
    assert_eq!(warmed.len(), at.len() * 32);
    assert_eq!(warmed, called);
    let err = e.warm(&ids, &[4], &mut warmed).unwrap_err();
    assert_eq!(err.code, turbo::status::INTERNAL, "a position past the input: {err:?}");
}

/// A gate that gives leave to every ask and keeps what each leave is told of
/// its encoder run.
#[derive(Default)]
struct Hearing(std::sync::Mutex<Vec<bool>>);

struct Leave<'a>(&'a Hearing);

impl Admitted for Leave<'_> {
    fn ran(&self, ok: bool) {
        self.0.0.lock().unwrap().push(ok);
    }
}

impl RunGate for Hearing {
    fn admit(&self) -> Result<Box<dyn Admitted + '_>, Error> {
        Ok(Box::new(Leave(self)))
    }
}

/// A call's leave is told how its encoder run ended, and nothing when the
/// call never runs one. The warming pass has no leave, so nobody hears it.
#[test]
fn a_calls_leave_hears_how_its_encoder_run_ended() {
    let gate = std::sync::Arc::new(Hearing::default());
    let heard = || std::mem::take(&mut *gate.0.lock().unwrap());
    let mut e = encoder(2, Some((3, DEVICE_UNAVAILABLE)));
    e.set_run_gate(gate.clone());
    let (ids, at, mut out) = ([101, 2023, 2003, 102], [0, 2, 3], Vec::new());
    e.warm(&ids, &at, &mut out).unwrap();
    e.states(&ids, &[], &mut out).unwrap();
    assert_eq!(heard(), [false; 0], "no call has run");
    e.states(&ids, &at, &mut out).unwrap();
    assert!(e.states(&ids, &at, &mut out).is_err() && e.warm(&ids, &at, &mut out).is_err());
    assert_eq!(heard(), [true, false]);
}

#[test]
fn the_pass_runs_the_encoder_once_a_session_and_never_after() {
    // Two sessions, two runs that succeed: a third encoder run, one the
    // heads' errors would flatten to INTERNAL, would fail the pass.
    model(2, Some((2, DEVICE_UNAVAILABLE))).warm().unwrap();
    model(1, Some((1, DEVICE_UNAVAILABLE))).warm().unwrap();
}

/// An encoder compiled at several lengths runs at each of them, on every
/// session, so that no call is the first at its length. The shortest here
/// holds no input at all: the pass's own is 27 tokens.
#[test]
fn the_pass_runs_every_length_on_every_session() {
    let model = model(2, None);
    let ran = with_frames(&[16, 32, 64, 128], || model.warm().unwrap());
    assert_eq!(ran, [27, 64, 128, 27, 64, 128]);
}

#[test]
fn a_failed_session_run_is_returned_with_the_cores_status() {
    for (sessions, runs) in [(1, 0), (2, 0), (2, 1)] {
        let err = model(sessions, Some((runs, DEVICE_UNAVAILABLE))).warm().unwrap_err();
        assert_eq!(err.code, DEVICE_UNAVAILABLE, "{sessions} sessions, run {runs} failed: {err:?}");
    }
}
