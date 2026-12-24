//! Public registry and real-model coverage for opt-in CJK quote arbitration.

use std::path::Path;

use turbo_analysis::annotate::Step;
use turbo_analysis::registry::{Registry, Spec};
use turbo_analysis::{Analyzer, Annotator, Document, Key};
use turbo_analysis_embed::{Device, EncoderOptions};
use turbo_analysis_layers::Sentences;
use turbo_sat::{QuoteContextDetector, SatOptions, SatQuoteContextProvider};
use turbo_sentdetect::RuleSentenceDetector;

type ByteSpans = Vec<(usize, usize)>;

fn run(analyzer: &Analyzer, text: &str, model: Option<&str>) -> ByteSpans {
    let mut docs = [Document::new(text)];
    for result in analyzer.run(&mut docs) {
        result.unwrap();
    }
    let doc = &docs[0];
    let provenance = doc.provenance(Key::<Sentences>::DEFAULT.id()).unwrap();
    assert_eq!(provenance.model.as_ref().map(|m| m.id.as_str()), model);
    doc.get::<Sentences>().unwrap().spans.iter().map(|(_, s)| (s.start as usize, s.end as usize)).collect()
}

#[test]
fn registry_requires_explicit_bundle_and_language_and_records_model() {
    let mut registry = Registry::<dyn Step>::default();
    registry.register(SatQuoteContextProvider);
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-sat-bundle");
    let spec = Spec { location: Some(bundle), options: Vec::new() }.with("device", "cpu");
    for invalid in [Spec::default(), spec.clone(), spec.clone().with("language", "en")] {
        assert!(registry.pipeline(&[("sat-quote-context", invalid)], |b| b).is_err());
    }
    let a = registry.pipeline(&[("sat-quote-context", spec.with("language", "jpn-JP"))], |b| b).unwrap();
    assert_eq!(a.plan(), vec![vec!["turbo-sentdetect:quote-context"]]);
    assert_eq!(run(&a, "京都です。大阪です。", Some("turboembed/tiny-sat")), [(0, 15), (15, 30)]);
}

/// The scored path on the tiny bundle. Its weights are no judge of a
/// sentence, so the threshold picks the model's answer: at 1 no score is
/// over it and the model keeps the document whole, at 0 it cuts after
/// every token. The detector removes the cut after the quote only when
/// the model keeps the quote and the attribution together, and a cut
/// that is no candidate stays either way.
#[test]
fn a_candidate_cut_follows_the_model_and_other_cuts_stay() {
    let mut registry = Registry::<dyn Step>::default();
    registry.register(SatQuoteContextProvider);
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-sat-bundle");
    let spec = Spec { location: Some(bundle), options: Vec::new() }.with("device", "cpu").with("language", "ja");
    let model = Some("turboembed/tiny-sat");
    let text = "彼女は「行く？」と聞いた。私はうなずいた。";
    let rules = Analyzer::builder().add(RuleSentenceDetector::new("ja")).build().unwrap();
    let split = from_parts(text, &["彼女は「行く？」", "と聞いた。", "私はうなずいた。"]);
    assert_eq!(run(&rules, text, None), split);
    let whole = registry.pipeline(&[("sat-quote-context", spec.clone().with("threshold", "1"))], |b| b).unwrap();
    assert_eq!(run(&whole, text, model), from_parts(text, &["彼女は「行く？」と聞いた。", "私はうなずいた。"]));
    let every = registry.pipeline(&[("sat-quote-context", spec.with("threshold", "0"))], |b| b).unwrap();
    assert_eq!(run(&every, text, model), split);
}

fn from_parts(text: &str, parts: &[&str]) -> ByteSpans {
    let mut end = 0;
    parts
        .iter()
        .map(|part| {
            let start = end + text[end..].find(part).unwrap();
            end = start + part.len();
            (start, end)
        })
        .collect()
}

#[test]
#[ignore = "requires the real sealed SaT-3L bundle and the frozen document fixture TSV"]
fn real_sat_3l_cjk_quote_receipt() {
    let bundle = turbo_pins::require(std::env::var_os("TURBO_TEST_SAT_BUNDLE").expect("set TURBO_TEST_SAT_BUNDLE"));
    let fixture = std::env::var("TURBO_TEST_QUOTE_DOCUMENTS").expect("set TURBO_TEST_QUOTE_DOCUMENTS");
    let data = std::fs::read_to_string(fixture).unwrap();
    assert_eq!(
        turbo_pins::sha256_hex(data.as_bytes()),
        "e490988eb7ab0a08db5245e9f1d1769f8933f8d071d872f220ba23f2201a1fd7",
        "expected the frozen #4789 fixture revision"
    );
    let model_id = "segment-any-text/sat-3l";
    let options = SatOptions {
        encoder: EncoderOptions { device: Device::Cpu, max_batch: 1, ..EncoderOptions::default() },
        ..SatOptions::default()
    };
    let build = |lang| {
        let d = QuoteContextDetector::open(lang, &bundle, &options).unwrap();
        let exec = d.execution().unwrap();
        let model = d.model().unwrap();
        assert_eq!(exec.backend, "cpu");
        assert_eq!(model.id, model_id);
        assert_eq!(model.sha256, "870dc3546681f99c60b269473a2765e637144705924dc134edcda2671daccdd2");
        eprintln!("{lang}: {model:?}; {exec:?}");
        Analyzer::builder().add(d).build().unwrap()
    };
    let ja = build("ja-JP");
    let zh = build("zh-Hans");
    let base = |lang| Analyzer::builder().add(RuleSentenceDetector::new(lang)).build().unwrap();
    let mut frozen_count = 0;
    let mut frozen_exact = 0;
    let mut before_exact = 0;
    let mut improved = Vec::new();
    for line in data.lines().filter(|s| !s.starts_with('#')) {
        let f: Vec<_> = line.splitn(6, '\t').collect();
        let [id, lang, bytes, _, _, text] = f.try_into().unwrap();
        let expected: ByteSpans = bytes
            .split(',')
            .map(|bounds| {
                let (start, end) = bounds.split_once(':').unwrap();
                (start.parse().unwrap(), end.parse().unwrap())
            })
            .collect();
        let without = run(&base(lang), text, None);
        let actual = match lang {
            "ja" => run(&ja, text, Some(model_id)),
            "zh" => run(&zh, text, Some(model_id)),
            _ => without.clone(),
        };
        if without != expected && actual == expected {
            improved.push(id);
        }
        frozen_count += 1;
        frozen_exact += usize::from(actual == expected);
        before_exact += usize::from(without == expected);
        eprintln!("{id}: gold {expected:?}; rules {without:?}; candidate {actual:?}");
    }
    assert_eq!((frozen_count, before_exact, frozen_exact), (15, 13, 15));
    assert_eq!(improved, ["ja-embedded-question", "zh-embedded-question"]);

    let checks: &[(&Analyzer, &str, &[&str])] = &[
        (&ja, "「行く？」私はうなずいた。", &["「行く？」", "私はうなずいた。"]),
        (
            &ja,
            "彼女は「彼が『行く？』と聞いた」と話した。私はうなずいた。",
            &["彼女は「彼が『行く？』と聞いた」と話した。", "私はうなずいた。"],
        ),
        (
            &ja,
            "彼女は『坊っちゃん』を読んだ。翌朝、感想を書いた。",
            &["彼女は『坊っちゃん』を読んだ。", "翌朝、感想を書いた。"],
        ),
        (&zh, "她问：“你要去吗？”我点了点头。", &["她问：“你要去吗？”", "我点了点头。"]),
        (
            &zh,
            "她说：“他问了‘你要去吗？’这个问题。”我点了点头。",
            &["她说：“他问了‘你要去吗？’这个问题。”", "我点了点头。"],
        ),
    ];
    for &(analyzer, text, parts) in checks {
        assert_eq!(run(analyzer, text, Some(model_id)), from_parts(text, parts), "{text}");
    }

    // Adjacent unspaced quotes are not arbitrated by this mode. They can
    // be separate turns or adjacent objects with one governing clause.
    for text in ["「行く？」「行きます。」彼女は笑った。", "「行く？」「行きます。」を続けて読み上げた。"]
    {
        let before = run(&base("ja"), text, None);
        let candidate = run(&ja, text, Some(model_id));
        assert_eq!(candidate, before, "{text}");
        eprintln!("adjacent quote unresolved: {text:?} {candidate:?}");
    }
}
