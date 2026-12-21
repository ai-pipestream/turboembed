//! The packed tagger with its BiLSTMs on a GPU (#860), at the trainer's
//! default sizes with random weights: its emissions are the CPU packed
//! path's within 1e-5, a sentence tags the same alone as in a batch, and
//! a release timing interleaved against the CPU path.
//!
//! The device is TURBO_TEST_DEVICE (cuda, levelzero, metal, or any with
//! :N); without it, or with cpu, the tests say they were skipped. Naming
//! the NPU or Hailo, which have no device BiLSTM, skips them with that
//! reason; they never run on the CPU in its place.
//! TURBO_TEST_REQUIRE_CUDA, TURBO_TEST_REQUIRE_LEVELZERO and
//! TURBO_TEST_REQUIRE_METAL do not choose the device: set to anything but
//! 0, the tests fail unless TURBO_TEST_DEVICE names a device of that
//! backend, as in the other device tests. A named device the tagger cannot
//! be made on fails them.

mod bilstm_random;

use std::time::Instant;

use bilstm_random::{model, sentences};
use turbo::device::Device;
use turbo_analysis::Annotator;
use turbo_postag::neural::BilstmPosTagger;

/// The GPU TURBO_TEST_DEVICE names, None when it names none or the CPU, or
/// Err with the backend when it names one with no device BiLSTM (the NPU,
/// Hailo).
fn selected() -> Result<Option<Device>, &'static str> {
    let named = std::env::var("TURBO_TEST_DEVICE").ok();
    let required = turbo_pins::device_required(&["cuda", "levelzero", "metal"]);
    let name = match turbo_pins::op_test_device(named.as_deref(), required).unwrap_or_else(|e| panic!("{e}")) {
        turbo_pins::OpDevice::NotABackend(backend) => return Err(backend),
        turbo_pins::OpDevice::Run(None) => return Ok(None),
        turbo_pins::OpDevice::Run(Some(name)) => name,
    };
    let device = Device::parse(name).unwrap_or_else(|e| panic!("TURBO_TEST_DEVICE={name}: {}", e.message));
    Ok((device != Device::Cpu).then_some(device))
}

fn skip(backend: &str) {
    println!("skipped: TURBO_TEST_DEVICE names the {backend} backend, which has no device BiLSTM tagger");
}

/// The GPU to test on, or None, having said why the test is skipped: no GPU
/// is named, or the named backend has no device BiLSTM. The tests then run
/// nothing, never the CPU in its place.
fn device() -> Option<Device> {
    match selected() {
        Ok(Some(device)) => Some(device),
        Ok(None) => {
            println!("skipped: TURBO_TEST_DEVICE names no GPU");
            None
        }
        Err(backend) => {
            skip(backend);
            None
        }
    }
}

fn on(device: Device, m: &turbo_postag::neural::BilstmPosModel) -> BilstmPosTagger {
    BilstmPosTagger::on_device(m.clone(), device).unwrap_or_else(|e| panic!("the tagger on {device:?}: {e}"))
}

#[test]
fn device_emissions_match_the_cpu() {
    let Some(device) = device() else { return };
    for (seed, stacked, crf) in [(1, false, true), (2, true, true), (3, false, false)] {
        let m = model(seed, stacked, crf);
        let (cpu, gpu) = (BilstmPosTagger::new(m.clone()), on(device, &m));
        let mut worst = 0f64;
        for sentence in sentences(seed, 24) {
            let (a, b) = (cpu.emissions(&sentence).unwrap(), gpu.emissions(&sentence).unwrap());
            let d = a.iter().zip(&b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()));
            worst = d.fold(worst, f64::max);
        }
        println!("{device:?} stacked {stacked}, crf {crf}: max abs emission diff from the CPU {worst:e}");
        assert!(worst < 1e-5, "{device:?} stacked {stacked}: {worst:e}");
    }
}

#[test]
fn a_sentence_tags_the_same_alone_and_in_a_batch_on_the_device() {
    let Some(device) = device() else { return };
    let m = model(4, true, true);
    let batch = sentences(4, 16);
    let together = on(device, &m).best_sequences(&batch).unwrap();
    for (sentence, seq) in batch.iter().zip(&together) {
        let alone = on(device, &m).best_sequences(&[sentence]).unwrap().remove(0);
        assert_eq!(alone.outcomes(), seq.outcomes(), "{sentence:?}");
    }
}

#[test]
fn each_backend_hashes_apart_and_the_same_every_time() {
    let Some(device) = device() else { return };
    let m = model(6, false, true);
    let hashes = [
        BilstmPosTagger::new(m.clone()).config_hash(),
        BilstmPosTagger::jvm_parity(m.clone()).config_hash(),
        on(device, &m).config_hash(),
    ];
    assert_eq!(on(device, &m).config_hash(), hashes[2], "the hash on {device:?} repeats");
    assert!(hashes[0] != hashes[1] && hashes[1] != hashes[2] && hashes[0] != hashes[2], "{hashes:x?}");
}

/// min, p50, mean and p99 of `v`, in ms.
fn summary(v: &mut [f64]) -> String {
    v.sort_by(f64::total_cmp);
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let p = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    format!("min {:.3} p50 {:.3} mean {:.3} p99 {:.3}", v[0], p(0.5), mean, p(0.99))
}

/// `n` sentences per call on the CPU packed path and on the device at
/// MODEL and at FASTEST, interleaved: `cold` the first call on a fresh tagger whose workspaces a
/// call of other words of the same shape has made (every word through the
/// char LSTM), `warm` the same call again with the representations cached
/// (the sentence layers, the output layer and the CRF). BILSTM_REPS calls
/// of each (default 30). A device with no FASTEST (Level Zero, Metal) times
/// the CPU and MODEL alone.
#[test]
#[ignore = "timing; run in release on an idle machine with a quiet GPU"]
fn device_tagger_timing() {
    let device = match selected() {
        Err(backend) => return skip(backend),
        Ok(device) => device.expect("set TURBO_TEST_DEVICE to a GPU"),
    };
    let reps: usize = std::env::var("BILSTM_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    for stacked in [false, true] {
        let m = model(5, stacked, true);
        for n in [1, 32, 256] {
            let batch = sentences(5, n);
            // The same shape in words the batch does not hold.
            let other: Vec<Vec<String>> = batch.iter().map(|s| s.iter().map(|w| format!("{w}q")).collect()).collect();
            let words: usize = batch.iter().map(Vec::len).sum();
            let mut times = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
            let fastest = BilstmPosTagger::on_device_at(m.clone(), device, turbo::device::Precision::Fastest).is_ok();
            for _ in 0..reps {
                let mut taggers = vec![BilstmPosTagger::new(m.clone()), on(device, &m)];
                if fastest {
                    taggers.push(on_fastest(device, &m));
                }
                for (k, tagger) in taggers.into_iter().enumerate() {
                    std::hint::black_box(tagger.best_sequences(&other).unwrap());
                    for call in &mut times[k] {
                        let t = Instant::now();
                        std::hint::black_box(tagger.best_sequences(&batch).unwrap());
                        call.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            let layers = 1 + stacked as usize;
            for (k, name) in ["cpu", "device", "device fastest"].iter().enumerate().take(2 + fastest as usize) {
                let [cold, warm] = &mut times[k];
                println!("layers {layers}, {n} sentences ({words} words), {name} cold: {}", summary(cold));
                println!("layers {layers}, {n} sentences ({words} words), {name} warm: {}", summary(warm));
            }
        }
    }
}

/// FASTEST (F16 weights) tags as MODEL does on at least 99.9% of the
/// words of random-weight models, its emissions within the F16 tier's 1e-2
/// of MODEL's, and hashes apart from
/// every other tier.
#[test]
fn fastest_stays_near_model_and_hashes_apart() {
    use turbo::device::Precision;
    let Some(device) = device() else { return };
    if let Device::LevelZero(_) | Device::Metal(_) = device {
        let m = model(7, false, true);
        assert!(BilstmPosTagger::on_device_at(m, device, Precision::Fastest).is_err(), "FASTEST on {device:?}");
        return;
    }
    let (mut words, mut same, mut worst) = (0usize, 0usize, 0f64);
    for (seed, stacked) in [(7, false), (8, true)] {
        let m = model(seed, stacked, true);
        let fast = BilstmPosTagger::on_device_at(m.clone(), device, Precision::Fastest)
            .unwrap_or_else(|e| panic!("the tagger at FASTEST on {device:?}: {e}"));
        let model_tier = on(device, &m);
        assert_eq!(fast.precision(), Precision::Fastest);
        assert_ne!(fast.config_hash(), model_tier.config_hash(), "FASTEST hashes apart from MODEL");
        assert_ne!(fast.config_hash(), BilstmPosTagger::new(m.clone()).config_hash(), "and from the CPU");
        assert_eq!(fast.config_hash(), on_fastest(device, &m).config_hash(), "and repeats");
        let batch = sentences(seed, 64);
        let (a, b) = (model_tier.best_sequences(&batch).unwrap(), fast.best_sequences(&batch).unwrap());
        for (x, y) in a.iter().zip(&b) {
            words += x.outcomes().len();
            same += x.outcomes().iter().zip(y.outcomes()).filter(|(p, q)| p == q).count();
        }
        for s in &batch[..8] {
            let (x, y) = (model_tier.emissions(s).unwrap(), fast.emissions(s).unwrap());
            let d = x.iter().zip(&y).flat_map(|(p, q)| p.iter().zip(q).map(|(a, b)| (a - b).abs()));
            worst = d.fold(worst, f64::max);
        }
    }
    let share = same as f64 / words as f64;
    println!("{device:?} FASTEST against MODEL: {same} of {words} tags equal ({share:.4}), emissions within {worst:e}");
    assert!(share >= 0.999, "FASTEST agrees with MODEL on {share} of the words");
    assert!(worst <= 1e-2, "FASTEST emissions {worst} from MODEL's");
}

fn on_fastest(device: Device, m: &turbo_postag::neural::BilstmPosModel) -> BilstmPosTagger {
    BilstmPosTagger::on_device_at(m.clone(), device, turbo::device::Precision::Fastest).unwrap()
}
