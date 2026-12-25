//! The finder on a device against the finder on the CPU with the same
//! `dslim/bert-base-NER` bundle: TURBO_NER_BUNDLE names the bundle,
//! TURBO_TEST_DEVICE the device (a backend name or a device index) and
//! TURBO_TEST_PRECISION its tier (model by default); the CPU runs at
//! exact. TURBO_TEST_MAX_SEQ, when set, is the sequence length both run
//! at: a device that compiles the encoder for one length (a Hailo HEF)
//! needs it, and the CPU runs at the same length so both cut the texts
//! the same way. Every text must give the same names, with the same types, and
//! each name's probability within the tier's bound of the CPU's, in one call
//! with the others and in a call of its own.

use std::path::{Path, PathBuf};

use turbo_analysis::Annotator;
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_namefind_dl::{Decoding, NameFinderDl, NameFinderDlOptions};

/// The largest probability difference allowed at f32: the core's largest
/// absolute difference for an f32 session's values
/// (`turbo::record::tolerance`).
const F32_BOUND: f64 = 1e-4;

/// The largest probability difference allowed at f16 and bf16, whose
/// record bounds only the cosine; as for SaT's device test
/// (analysis/sat/tests/device.rs).
const F16_BOUND: f64 = 1e-2;

/// The largest probability difference allowed at i8 (a Hailo HEF
/// quantized on calibration text), whose record bounds only the cosine.
/// Piece decoding moves most: a piece inside a word, which the model was not
/// trained to label, can carry a probability the CPU is unsure of too. A HEF
/// compiled without `"outliers": "split"` gave 0.826 for "ina Georgieva"
/// where the CPU gives 0.946, and does not pass. Every probability must also
/// be finite and within [0, 1].
const I8_BOUND: f64 = 5e-2;

/// Texts with names: plain ones, then letters outside ASCII, a combining
/// mark, emoji, and punctuation against the names. The CPU is SURE of every
/// name with either decoding. Where it is not, as for the pieces of "Zoë",
/// the rounding of a tier decides which label wins.
const NAMED: [&str; 10] = [
    "Angela Merkel met Emmanuel Macron and Kristalina Georgieva in Paris to discuss the European Union budget.",
    "She lives in (Paris),France.",
    "Apple opened a store on Fifth Avenue in New York, said Tim Cook.",
    "The United Nations met in Geneva on Monday; Antonio Guterres spoke first.",
    "Lionel Messi joined Inter Miami from Paris Saint-Germain in 2023.",
    "François Hollande met José in São Paulo.",
    "Jörg flew from Zürich to São Paulo with François.",
    "The ship left Sa\u{303}o Paulo on Monday.",
    "🎉 Tim Cook 👩‍🚀 came to Berlin 🇩🇪!",
    "\"Tim Cook\" (Apple); [New York] -- 'London'... Paris?!",
];

/// The least probability of a name in NAMED on the CPU.
const SURE: f64 = 0.9;

/// Texts without a name: words, nothing at all, and no letter.
const NAMELESS: [&str; 3] = ["no names here at all", "", "12:30, 42% ... !!! 🎉"];

/// A text longer than a chunk of words, whose first chunk ends inside a name.
fn across_a_chunk() -> String {
    let split = NameFinderDlOptions::default().split;
    let plain = "The harbor master wrote down every ship that came in and what it carried , then went home .";
    let mut words: Vec<&str> = plain.split(' ').cycle().take(split - 3).collect();
    words.extend("Yesterday evening Tim Cook was in Paris .".split(' '));
    words.extend(plain.split(' ').cycle().take(split / 2));
    words.join(" ")
}

fn device() -> Option<Device> {
    let d = std::env::var("TURBO_TEST_DEVICE").ok()?;
    Some(match d.parse() {
        Ok(i) => Device::Index(i),
        Err(_) => Device::Backend(d),
    })
}

fn precision() -> Precision {
    match std::env::var("TURBO_TEST_PRECISION").as_deref() {
        Err(_) | Ok("model") => Precision::Model,
        Ok("fastest") => Precision::Fastest,
        Ok("exact") => Precision::Exact,
        Ok(p) => panic!("TURBO_TEST_PRECISION={p}: model, fastest or exact"),
    }
}

fn max_seq() -> u32 {
    std::env::var("TURBO_TEST_MAX_SEQ").map_or(0, |s| s.parse().expect("TURBO_TEST_MAX_SEQ is a length"))
}

fn open(dir: &Path, encoder: EncoderOptions, decoding: Decoding) -> NameFinderDl {
    NameFinderDl::open(dir, &NameFinderDlOptions { encoder, decoding, ..NameFinderDlOptions::default() })
        .unwrap_or_else(|e| panic!("{e}"))
}

#[test]
#[ignore = "needs TURBO_NER_BUNDLE naming a dslim/bert-base-NER bundle (bundle/recipes/dslim-bert-base-ner.json) and TURBO_TEST_DEVICE a device"]
fn a_device_finds_the_names_the_cpu_finds() {
    let dir = turbo_pins::require(PathBuf::from(std::env::var("TURBO_NER_BUNDLE").expect("TURBO_NER_BUNDLE")));
    let Some(device) = device() else { panic!("TURBO_TEST_DEVICE names no device") };
    let long = across_a_chunk();
    let texts: Vec<&str> = NAMED.into_iter().chain([long.as_str()]).chain(NAMELESS).collect();
    let inputs: Vec<_> = texts.iter().map(|t| (*t, vec![(0, t.len())])).collect();
    for decoding in [Decoding::Word, Decoding::Piece] {
        let exact = EncoderOptions { precision: Precision::Exact, max_seq: max_seq(), ..Default::default() };
        let cpu = open(&dir, exact, decoding);
        let dev = open(
            &dir,
            EncoderOptions { device: device.clone(), precision: precision(), max_seq: max_seq(), ..Default::default() },
            decoding,
        );
        let execution = dev.execution().unwrap();
        assert_ne!(execution.backend, "cpu", "{execution:?}");
        let bound = if execution.precision.starts_with("f32") {
            F32_BOUND
        } else if execution.precision.starts_with("i8") {
            I8_BOUND
        } else {
            F16_BOUND
        };
        let want = cpu.find(&inputs).unwrap();
        // The comparison means nothing where the CPU finds nothing or is unsure.
        for (i, (text, w)) in texts.iter().zip(&want).enumerate() {
            assert_eq!(w.is_empty(), i > NAMED.len(), "{decoding:?}: the CPU finds {w:?} in {text:?}");
            assert!(w.iter().all(|c| c.probability >= SURE), "{decoding:?}: the CPU is unsure of {w:?} in {text:?}");
        }
        let cut = long.find("Tim Cook").unwrap();
        let whole = want[NAMED.len()].iter().any(|c| (c.start, c.end) == (cut, cut + "Tim Cook".len()));
        assert!(whole, "{decoding:?}: the CPU cuts the name at the end of a chunk: {:?}", want[NAMED.len()]);
        // Together the rows are padded to the longest of them, alone they are not.
        let together = dev.find(&inputs).unwrap();
        let alone: Vec<_> = inputs.iter().map(|i| dev.find(std::slice::from_ref(i)).unwrap().remove(0)).collect();
        let mut largest = 0f64;
        let runs = together.iter().zip(&alone).flat_map(|(t, a)| [t, a]);
        for ((text, w), g) in texts.iter().zip(&want).flat_map(|x| [x, x]).zip(runs) {
            let names = |c: &[turbo_namefind_dl::decode::Candidate]| {
                c.iter().map(|c| (c.start, c.end, c.kind)).collect::<Vec<_>>()
            };
            assert_eq!(names(w), names(g), "{decoding:?} on {execution:?}: {text:?}");
            for (a, b) in w.iter().zip(g) {
                for c in [a, b] {
                    let p = c.probability;
                    assert!(
                        (0.0..=1.0).contains(&p),
                        "{decoding:?} on {execution:?}: {text:?} {:?}: probability {p} is not in [0, 1]",
                        &text[c.start..c.end]
                    );
                }
                let diff = (a.probability - b.probability).abs();
                assert!(diff <= bound, "{decoding:?}: {text:?} {:?}: {diff:e} over {bound}", &text[a.start..a.end]);
                largest = largest.max(diff);
            }
        }
        let n: usize = want.iter().map(Vec::len).sum();
        eprintln!("{decoding:?} on {execution:?}: {n} names, largest probability difference {largest:.1e}");
    }
}
