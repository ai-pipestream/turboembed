//! Mixed-device and precision alignment tests for GLiREL and GLiNER2
//! construction (`#2924`): ensures `GlirelRelations::new` and
//! `Gliner2Relations::new` never leave heads on CPU or a mismatched device or
//! precision beside the encoder.

mod device_support;

use device_support::*;
use turbo::device::{Device, Precision};
use turbo::safetensors::File;
use turbo_analysis::{ModelRef, Span};
use turbo_relation::encoder::{DebertaEncoder, Device as EmbedDevice, EncoderOptions};
use turbo_relation::zeroshot::{Mention, RelationScorer};
use turbo_relation::{gliner2, glirel};

fn model_ref() -> ModelRef {
    ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() }
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}/reduced.safetensors", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn glirel_specials() -> glirel::prompt::Specials {
    glirel::prompt::Specials { cls: 101, sep: 102, rel: 30000 }
}

fn gliner2_specials() -> gliner2::prompt::Specials {
    gliner2::prompt::Specials { sep_struct: 30000, sep_text: 30001, p: 30002, r: 30003 }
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

fn assert_glirel_parity(cpu: &glirel::GlirelRelations, model: &glirel::GlirelRelations, label: &str) {
    let labels = ["founded", "located in", "works for"];
    let text = TEXTS[2];
    let entities = [(0usize, 0usize), (2, 2), (4, 5)];
    let pairs = [(0usize, 1usize), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)];

    let (want_pass, got_pass) = (cpu.pass(text, &labels).unwrap(), model.pass(text, &labels).unwrap());
    let (want_logits, got_logits) =
        (cpu.logits(&want_pass, &entities, &pairs).unwrap(), model.logits(&got_pass, &entities, &pairs).unwrap());
    let d_pass = worst(&want_logits, &got_logits, &format!("{label} pass+logits"));
    assert!(d_pass <= BOUND, "{label} pass+logits diff {d_pass} > {BOUND}");

    let want_ext = cpu.extract(text, &entities, &labels, 0.0).unwrap();
    let got_ext = model.extract(text, &entities, &labels, 0.0).unwrap();
    assert_eq!(want_ext.len(), got_ext.len(), "{label} extract count");
    for (w, g) in want_ext.iter().zip(&got_ext) {
        assert_eq!((w.head, w.tail, w.label), (g.head, g.tail, g.label), "{label} extract keys");
        assert!((w.score - g.score).abs() <= BOUND, "{label} extract score {} vs {}", w.score, g.score);
    }

    let words = glirel::words::split(text);
    let mentions: Vec<Mention<'_>> = entities
        .iter()
        .map(|&(s, e)| Mention { span: Span::new(words[s].start as u32, words[e].end as u32), kind: "ENT" })
        .collect();
    let pairs_u32: Vec<(u32, u32)> = pairs.iter().map(|&(a, b)| (a as u32, b as u32)).collect();
    let (mut want_scores, mut got_scores) = (Vec::new(), Vec::new());
    cpu.score(text, &mentions, &pairs_u32, &labels, &mut want_scores).unwrap();
    model.score(text, &mentions, &pairs_u32, &labels, &mut got_scores).unwrap();
    let d_score = worst(&want_scores, &got_scores, &format!("{label} scorer"));
    assert!(d_score <= BOUND, "{label} scorer diff {d_score} > {BOUND}");
}

#[test]
fn cpu_glirel_mixed_refusals_and_cpu_construction_hold() {
    let raw = fixture("glirel");
    let file = File::parse("reduced", &raw).unwrap();
    let tok = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();

    assert!(glirel::heads::Heads::load_on(&file, 32, (Device::Cpu, Precision::Fastest), Device::Cpu).is_err());
    if !linked("levelzero") {
        assert!(
            glirel::heads::Heads::load_on(&file, 32, (Device::Cpu, Precision::Model), Device::LevelZero(0)).is_err()
        );
    }
    assert!(glirel::heads::Heads::load_on(&file, 32, (Device::Cpu, Precision::Model), Device::Metal(0)).is_err());

    if !cuda_linked() {
        assert!(glirel::heads::Heads::load_on(&file, 32, (Device::Cuda(0), Precision::Model), Device::Cpu).is_err());
        assert!(glirel::heads::Heads::load_on(&file, 32, (Device::Cpu, Precision::Model), Device::Cuda(0)).is_err());
    }

    let heads = glirel::heads::Heads::load(&file, 32).unwrap();
    let model = glirel::GlirelRelations::new(cpu(), heads, tok, glirel_specials(), model_ref(), 512).unwrap();
    assert_eq!(model.recurrent_device(), Device::Cpu);
    assert_eq!(model.heads_device(), Device::Cpu);
    assert_glirel_parity(&model, &model, "cpu");
}

#[test]
fn cuda_mixed_glirel_and_gliner2_heads_place_to_encoder_targets_and_match_cpu() {
    let Some(cuda_probe) = open_cuda_encoder() else { return };
    let target = cuda_probe.heads_target();
    assert!(matches!(target, Device::Cuda(_)), "expected CUDA heads target, got {target:?}");
    drop(cuda_probe);

    let raw_rel = fixture("glirel");
    let file_rel = File::parse("reduced", &raw_rel).unwrap();
    let cpu_heads = glirel::heads::Heads::load(&file_rel, 32).unwrap();
    let cpu_tok = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();
    let cpu_model =
        glirel::GlirelRelations::new(cpu(), cpu_heads, cpu_tok, glirel_specials(), model_ref(), 512).unwrap();

    // Mixed placements passed with a CUDA encoder must migrate to (target, target).
    let mixed_cases = [
        ("gpu-lstm-cpu-heads", (target, Precision::Model), Device::Cpu),
        ("cpu-lstm-gpu-heads", (Device::Cpu, Precision::Model), target),
        ("gpu-fastest-cpu-heads", (target, Precision::Fastest), Device::Cpu),
        ("gpu-fastest-gpu-heads", (target, Precision::Fastest), target),
    ];
    for (case_name, lstm_in, heads_in) in mixed_cases {
        let cuda_enc = open_cuda_encoder().unwrap();
        let heads = glirel::heads::Heads::load_on(&file_rel, 32, lstm_in, heads_in).unwrap();
        let tok = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();
        let model = glirel::GlirelRelations::new(cuda_enc, heads, tok, glirel_specials(), model_ref(), 512).unwrap();
        assert_eq!(model.recurrent_device(), target, "{case_name}: recurrent_device");
        assert_eq!(model.heads_device(), target, "{case_name}: heads_device");
        assert_glirel_parity(&cpu_model, &model, case_name);
    }

    // GPU/mixed heads passed with a CPU encoder must migrate to (Cpu, Cpu).
    for (case_name, lstm_in, heads_in) in [
        ("gpu-lstm-cpu-heads-on-cpu-enc", (target, Precision::Model), Device::Cpu),
        ("cpu-lstm-gpu-heads-on-cpu-enc", (Device::Cpu, Precision::Model), target),
        ("gpu-both-on-cpu-enc", (target, Precision::Model), target),
    ] {
        let heads = glirel::heads::Heads::load_on(&file_rel, 32, lstm_in, heads_in).unwrap();
        let tok = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();
        let model = glirel::GlirelRelations::new(cpu(), heads, tok, glirel_specials(), model_ref(), 512).unwrap();
        assert_eq!(model.recurrent_device(), Device::Cpu, "{case_name}: recurrent_device");
        assert_eq!(model.heads_device(), Device::Cpu, "{case_name}: heads_device");
        assert_glirel_parity(&cpu_model, &model, case_name);
    }

    // GLiNER2 GPU heads passed with a CPU encoder must also migrate back to Cpu.
    let raw_g2 = fixture("gliner2");
    let file_g2 = File::parse("reduced", &raw_g2).unwrap();
    let g2_heads = gliner2::heads::Heads::load_on(&file_g2, 32, 8, target).unwrap();
    assert_eq!(g2_heads.heads_device(), target);
    let g2_tok = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();
    let g2_on_cpu = gliner2::Gliner2Relations::new(cpu(), g2_heads, g2_tok, gliner2_specials(), model_ref()).unwrap();
    assert_eq!(g2_on_cpu.recurrent_device(), Device::Cpu);
    assert_eq!(g2_on_cpu.heads_device(), Device::Cpu);
}
