//! Concurrent multi-session GLiNER2 and GLiREL scoring and head placement
//! verification (`#2924`): four threads running simultaneously across
//! `with_sessions(4)` lease independent device head workspaces without drift.

mod device_support;

use std::sync::{Arc, Barrier};

use device_support::*;
use turbo::safetensors::File;
use turbo_analysis::ModelRef;
use turbo_relation::{gliner2, glirel};

fn model_ref() -> ModelRef {
    ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() }
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}/reduced.safetensors", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn concurrent_gliner2_and_glirel_sessions_match_and_report_device_heads() {
    let mut enc2 = device();
    enc2.open_sessions(4).unwrap();
    let h2 = gliner2::heads::Heads::load(&File::parse("reduced", &fixture("gliner2")).unwrap(), 32, 8).unwrap();
    let tok2 = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();
    let sp2 = gliner2::prompt::Specials { sep_struct: 30000, sep_text: 30001, p: 30002, r: 30003 };
    let m2 = Arc::new(gliner2::Gliner2Relations::new(enc2, h2, tok2, sp2, model_ref()).unwrap());

    let mut encr = device();
    encr.open_sessions(4).unwrap();
    let hr = glirel::heads::Heads::load(&File::parse("reduced", &fixture("glirel")).unwrap(), 32).unwrap();
    let tokr = turbo::sentencepiece::SentencePiece::parse(&spm()).unwrap();
    let spr = glirel::prompt::Specials { cls: 101, sep: 102, rel: 30000 };
    let mr = Arc::new(glirel::GlirelRelations::new(encr, hr, tokr, spr, model_ref(), 512).unwrap());

    let backend = m2.execution().unwrap().backend.as_str();
    match backend {
        "cuda" => {
            assert!(matches!(m2.recurrent_device(), turbo::device::Device::Cuda(_)));
            assert!(matches!(m2.heads_device(), turbo::device::Device::Cuda(_)));
            assert!(matches!(mr.recurrent_device(), turbo::device::Device::Cuda(_)));
            assert!(matches!(mr.heads_device(), turbo::device::Device::Cuda(_)));
        }
        "levelzero" => {
            assert!(matches!(m2.heads_device(), turbo::device::Device::LevelZero(_)));
            assert!(matches!(mr.recurrent_device(), turbo::device::Device::LevelZero(_)));
            assert!(matches!(mr.heads_device(), turbo::device::Device::LevelZero(_)));
        }
        "metal" => {
            assert_eq!(m2.heads_device(), turbo::device::Device::Cpu);
            assert!(matches!(mr.recurrent_device(), turbo::device::Device::Metal(_)));
            assert_eq!(mr.heads_device(), turbo::device::Device::Cpu);
        }
        _ => {
            assert_eq!(m2.heads_device(), turbo::device::Device::Cpu);
            assert_eq!(mr.recurrent_device(), turbo::device::Device::Cpu);
            assert_eq!(mr.heads_device(), turbo::device::Device::Cpu);
        }
    }

    let labels = ["founded", "located in", "works for"];
    let text = TEXTS[2];
    let want2 = m2.pass(text, &labels).unwrap().labels.into_iter().map(|l| (l.count, l.logits)).collect::<Vec<_>>();
    let ents = [(0usize, 0usize), (2, 2), (4, 5)];
    let wantr = mr.extract(text, &ents, &labels, 0.0).unwrap();

    let barrier = Arc::new(Barrier::new(4));
    std::thread::scope(|s| {
        for _ in 0..4 {
            let (m2, mr, b) = (Arc::clone(&m2), Arc::clone(&mr), Arc::clone(&barrier));
            let (w2, wr) = (&want2, &wantr);
            s.spawn(move || {
                b.wait();
                for _ in 0..12 {
                    let got2: Vec<_> =
                        m2.pass(text, &labels).unwrap().labels.into_iter().map(|l| (l.count, l.logits)).collect();
                    assert_eq!(&got2, w2);
                    assert_eq!(&mr.extract(text, &ents, &labels, 0.0).unwrap(), wr);
                }
            });
        }
    });
}
