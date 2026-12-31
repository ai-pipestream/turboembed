use std::path::PathBuf;

use turbo::device::{Device, Precision};
use turbo::safetensors::File;
use turbo::sentencepiece::SentencePiece;
use turbo_analysis::ModelRef;
use turbo_analysis_embed::{Device as EmbedDevice, EncoderOptions};

use super::heads::Heads;
use super::prompt::Specials;
use super::{DebertaEncoder, GlirelRelations};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bundle() -> PathBuf {
    root().join("testdata/tiny-deberta-bundle")
}

fn reduced_heads_file() -> Vec<u8> {
    std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glirel/reduced.safetensors")).unwrap()
}

fn load_heads(bytes: &[u8], lstm_target: (Device, Precision), heads_device: Device) -> Result<Heads, String> {
    let file = File::parse("reduced", bytes).map_err(|e| e.message)?;
    Heads::load_on(&file, 32, lstm_target, heads_device)
}

fn model_ref() -> ModelRef {
    ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() }
}

fn spm() -> SentencePiece {
    let bytes = std::fs::read(root().join("testdata/sentencepiece/unigram-identity.model")).unwrap();
    SentencePiece::parse(&bytes).unwrap()
}

fn specials() -> Specials {
    Specials { cls: 101, sep: 102, rel: 30000 }
}

fn linked(backend: &str) -> bool {
    let v = unsafe { std::ffi::CStr::from_ptr(turbo::turbo_version()) }.to_string_lossy();
    v.split(' ').any(|w| w == backend)
}

fn cuda_linked() -> bool {
    linked("cuda")
}

fn open_cuda_encoder() -> Option<DebertaEncoder> {
    if !cuda_linked() {
        assert!(
            turbo_pins::device_required(&["cuda"]).is_none(),
            "TURBO_TEST_REQUIRE_CUDA set, but libturbo was built without the cuda feature"
        );
        return None;
    }
    let opts = EncoderOptions { device: EmbedDevice::Backend("cuda".into()), ..Default::default() };
    match DebertaEncoder::open(&bundle(), &opts) {
        Ok(enc) => Some(enc),
        Err(e) => {
            assert!(turbo_pins::device_skip_allowed("cuda"), "CUDA encoder required: {e}");
            None
        }
    }
}

#[test]
fn the_heads_read_no_encoder_on_the_npu() {
    for backend in ["cpu", "cuda", "levelzero", "metal", "hailo"] {
        assert!(super::reads_from(backend).is_ok(), "{backend}");
    }
    let e = super::reads_from("npu").unwrap_err();
    assert_eq!(e.code, turbo::status::UNSUPPORTED_OPTION);
    assert!(e.message.contains("misses the accuracy limits on the npu backend"), "{}", e.message);
}

#[test]
fn cpu_refusals_and_atomic_place_on_hold() {
    let bytes = reduced_heads_file();
    assert!(load_heads(&bytes, (Device::Cpu, Precision::Fastest), Device::Cpu).is_err());
    if !linked("levelzero") {
        assert!(load_heads(&bytes, (Device::Cpu, Precision::Model), Device::LevelZero(0)).is_err());
    }
    assert!(load_heads(&bytes, (Device::Cpu, Precision::Model), Device::Metal(0)).is_err());

    let mut heads = load_heads(&bytes, (Device::Cpu, Precision::Model), Device::Cpu).unwrap();
    assert!(heads.place_on((Device::Cpu, Precision::Fastest), Device::Cpu).is_err());
    assert_eq!(heads.lstm_target(), (Device::Cpu, Precision::Model));
    assert_eq!(heads.heads_device(), Device::Cpu);

    assert!(heads.place_on((Device::Cpu, Precision::Model), Device::Metal(0)).is_err());
    assert_eq!(heads.lstm_target(), (Device::Cpu, Precision::Model));
    assert_eq!(heads.heads_device(), Device::Cpu);

    assert!(heads.place_on((Device::Cpu, Precision::Model), Device::Cuda(99)).is_err());
    assert_eq!(heads.lstm_target(), (Device::Cpu, Precision::Model));
    assert_eq!(heads.heads_device(), Device::Cpu);

    if !cuda_linked() {
        assert!(load_heads(&bytes, (Device::Cuda(0), Precision::Model), Device::Cpu).is_err());
        assert!(load_heads(&bytes, (Device::Cpu, Precision::Model), Device::Cuda(0)).is_err());
    }

    for enc in [
        DebertaEncoder::open_cpu(&bundle()).unwrap(),
        DebertaEncoder::open(&bundle(), &EncoderOptions::default()).unwrap(),
    ] {
        let model = GlirelRelations::new(
            enc,
            load_heads(&bytes, (Device::Cpu, Precision::Model), Device::Cpu).unwrap(),
            spm(),
            specials(),
            model_ref(),
            512,
        )
        .unwrap();
        assert_eq!(model.heads.lstm_target(), (Device::Cpu, Precision::Model));
        assert_eq!(model.recurrent_device(), Device::Cpu);
        assert_eq!(model.heads_device(), Device::Cpu);
        assert!(!model.heads.has_cuda());
    }
}

#[test]
fn glirel_new_aligns_mixed_devices_and_precision_with_encoder() {
    let Some(cuda_enc) = open_cuda_encoder() else { return };
    let target = cuda_enc.heads_target();
    let expected_lstm = cuda_enc.lstm_target();
    assert_eq!(expected_lstm, (target, Precision::Model));
    let bytes = reduced_heads_file();

    // Mixed construction cases onto CUDA encoder:
    // 1. GPU recurrent + CPU heads
    // 2. CPU recurrent + GPU heads
    // 3. GPU Fastest recurrent + CPU heads
    // 4. GPU Fastest recurrent + GPU heads
    for (lstm_in, heads_in) in [
        ((target, Precision::Model), Device::Cpu),
        ((Device::Cpu, Precision::Model), target),
        ((target, Precision::Fastest), Device::Cpu),
        ((target, Precision::Fastest), target),
    ] {
        let enc = DebertaEncoder::open(
            &bundle(),
            &EncoderOptions { device: EmbedDevice::Backend("cuda".into()), ..Default::default() },
        )
        .unwrap();
        let heads = load_heads(&bytes, lstm_in, heads_in).unwrap();
        let model = GlirelRelations::new(enc, heads, spm(), specials(), model_ref(), 512).unwrap();
        assert_eq!(model.heads.lstm_target(), expected_lstm, "from ({lstm_in:?}, {heads_in:?})");
        assert_eq!(model.recurrent_device(), target, "from ({lstm_in:?}, {heads_in:?})");
        assert_eq!(model.heads_device(), target, "from ({lstm_in:?}, {heads_in:?})");
        assert!(model.heads.has_cuda(), "from ({lstm_in:?}, {heads_in:?})");
    }

    // GPU or mixed heads placed onto a CPU encoder move both axes to CPU.
    for (lstm_in, heads_in) in [
        ((target, Precision::Model), Device::Cpu),
        ((Device::Cpu, Precision::Model), target),
        ((target, Precision::Model), target),
        ((target, Precision::Fastest), target),
    ] {
        let cpu_enc = DebertaEncoder::open_cpu(&bundle()).unwrap();
        let heads = load_heads(&bytes, lstm_in, heads_in).unwrap();
        let model = GlirelRelations::new(cpu_enc, heads, spm(), specials(), model_ref(), 512).unwrap();
        assert_eq!(model.heads.lstm_target(), (Device::Cpu, Precision::Model));
        assert_eq!(model.recurrent_device(), Device::Cpu);
        assert_eq!(model.heads_device(), Device::Cpu);
        assert!(!model.heads.has_cuda());
    }

    // Failed ordinal switches leave existing head placement untouched.
    let mut gpu_lstm_cpu_heads = load_heads(&bytes, (target, Precision::Model), Device::Cpu).unwrap();
    assert!(gpu_lstm_cpu_heads.place_on((target, Precision::Model), Device::Cuda(99)).is_err());
    assert_eq!(gpu_lstm_cpu_heads.lstm_target(), (target, Precision::Model));
    assert_eq!(gpu_lstm_cpu_heads.heads_device(), Device::Cpu);

    let mut cpu_lstm_gpu_heads = load_heads(&bytes, (Device::Cpu, Precision::Model), target).unwrap();
    assert!(cpu_lstm_gpu_heads.place_on((Device::Cuda(99), Precision::Model), target).is_err());
    assert_eq!(cpu_lstm_gpu_heads.lstm_target(), (Device::Cpu, Precision::Model));
    assert_eq!(cpu_lstm_gpu_heads.heads_device(), target);
}
