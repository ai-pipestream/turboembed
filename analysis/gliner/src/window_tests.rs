use super::{boundaries, *};
use crate::window::{Refusal, pack_windows};
use turbo_analysis::{Analyzer, Annotator, Bound, Document, Evidence, Ix, Key, Layer, Provenance, Span, Spans, View};
use turbo_analysis_layers::{Entities, Sentences, Tokens};

fn document(words: &[&str], sentence_size: Option<usize>) -> Document {
    let text = words.join(" ");
    let mut doc = Document::new(text);
    let view = doc.get::<View>().unwrap().id();
    let mut spans = Spans::new(view);
    let mut offset = 0;
    for word in words {
        spans.push(Span::new(offset, offset + word.len() as u32));
        offset += word.len() as u32 + 1;
    }
    let sentence = sentence_size.map(|size| {
        let (a, b) = spans.columns();
        let mut s = Spans::new(view);
        // Empty leading/trailing sentences must not change the windows.
        s.push(Span::new(0, 0));
        for i in (0..a.len()).step_by(size) {
            s.push(Span::new(a[i], b[(i + size).min(b.len()) - 1]));
        }
        let end = b.last().copied().unwrap_or(0);
        s.push(Span::new(end, end));
        doc.add(&Key::DEFAULT, Sentences { spans: s }, Provenance::by("fixture:sentences")).unwrap();
        (0..words.len()).map(|i| Ix::new((i / size + 1) as u32)).collect()
    });
    doc.add(&Key::DEFAULT, Tokens { spans, sentence }, Provenance::by("fixture:tokens")).unwrap();
    doc
}
fn schema(mode: Decode) -> ExtractionSchema {
    ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, mode).unwrap()
}

#[test]
fn sentence_windows_match_standalone_union_with_named_evidence() {
    let model = boundaries::model();
    let mut words = vec!["Zoë"; 2048];
    words[1025] = "\u{200B}";
    words[1026] = "\u{FEFF}";
    words[1027] = "🙂";
    for mode in [Decode::Flat, Decode::Nested] {
        let schema = schema(mode);
        let doc = document(&words, Some(4));
        let tokens = doc.get::<Tokens>().unwrap();
        let windows =
            pack_windows(&model, &schema, doc.get::<View>().unwrap(), tokens, doc.get::<Sentences>()).unwrap();
        assert!(windows.len() > 1);
        assert!(windows.iter().all(|w| w.tokens.start % 4 == 0 && w.tokens.end % 4 == 0));
        let mut expected = Vec::new();
        for w in &windows {
            let independent = model.pack(&words[w.tokens.clone()], &schema).unwrap();
            assert_eq!(w.packed.ids, independent.ids);
            assert_eq!(w.packed.words, independent.words);
            assert_eq!(w.packed.prompts, independent.prompts);
            for mut c in model.predict(&words[w.tokens.clone()], &schema).unwrap() {
                c.start += w.tokens.start;
                c.end += w.tokens.start;
                expected.push(c);
            }
        }
        for w in &windows {
            assert!(expected.iter().any(|c| c.start == w.tokens.start));
            assert!(expected.iter().any(|c| c.end == w.tokens.end));
        }
        let pipeline = Analyzer::builder()
            .given(Key::<Tokens>::DEFAULT)
            .given(Key::<Sentences>::DEFAULT)
            .step(Bound::new(GlinerAnnotator::new(model.clone(), schema)).write(0, "ner").write(1, "ner"))
            .build()
            .unwrap();
        let mut docs = vec![doc];
        for r in pipeline.run(&mut docs) {
            r.unwrap();
        }
        let mut doc = docs.pop().unwrap();
        let key = Key::<Entities>::named("ner");
        let entities = doc.require(&key).unwrap();
        let decisions = doc.require(&Key::<Decisions>::named("ner")).unwrap();
        assert_eq!(entities.len(), expected.len());
        assert!(!expected.is_empty());
        let (a, b) = entities.spans.columns();
        let text = doc.get::<View>().unwrap().text();
        for (i, c) in expected.iter().enumerate() {
            assert_eq!((entities.tokens[i].start.get(), entities.tokens[i].end.get()), (c.start, c.end));
            assert_eq!(entities.kind[i].0 as usize, c.label);
            assert_eq!(entities.score[i], f64::from(c.score));
            assert_eq!(decisions.logits[i], c.logit);
            assert_eq!(&text[a[i] as usize..b[i] as usize], words[c.start..c.end].join(" "));
            assert!(windows.iter().any(|w| c.start >= w.tokens.start && c.end <= w.tokens.end));
        }
        let ev = GlinerAnnotator::evidence(&doc, key, Key::named("ner")).unwrap();
        ev.verify(&doc).unwrap();
        assert_eq!(ev.raw.len(), entities.len());
        let mut provenance = Provenance::by("fixture:evidence");
        provenance.reads = vec![key.id(), Key::<Decisions>::named("ner").id()];
        doc.add(&Key::<Evidence<Entities>>::named("ner"), ev, provenance).unwrap();
        let mut codecs = turbo_analysis_layers::export::codecs();
        codecs.register::<Decisions>();
        let graph = turbo_analysis::export::export(&doc, &codecs).unwrap();
        let back = turbo_analysis::export::import(&graph, &codecs).unwrap();
        back.require(&Key::<Evidence<Entities>>::named("ner")).unwrap().verify(&back).unwrap();
    }
}

#[test]
fn word_and_subword_limits_include_prompt_and_eos() {
    let schema = schema(Decode::Flat);
    let model = boundaries::model_with_sequence(1024);
    let doc = document(&vec!["a"; 800], None);
    let windows =
        pack_windows(&model, &schema, doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), None).unwrap();
    assert_eq!(windows.iter().map(|w| w.tokens.len()).collect::<Vec<_>>(), vec![384, 384, 32]);
    for w in windows {
        assert!(w.packed.ids.len() <= 1024);
    }
    let model = boundaries::model();
    let doc = document(&vec!["a"; 100], None);
    let windows =
        pack_windows(&model, &schema, doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), None).unwrap();
    assert!(windows.iter().all(|w| w.packed.ids.len() <= 32));
    assert!(windows[0].packed.ids.len() >= 31);
    let small = document(&["Zoë", "🙂"], None);
    let w = pack_windows(&model, &schema, small.get::<View>().unwrap(), small.get::<Tokens>().unwrap(), None).unwrap();
    assert_eq!(w.len(), 1);
    assert_eq!(w[0].packed.ids, model.pack(&["Zoë", "🙂"], &schema).unwrap().ids);
}

#[test]
fn an_oversized_sentence_is_refused_with_its_limit_and_counts() {
    let model = boundaries::model();
    let schema = schema(Decode::Flat);
    let sequence = model.encoder_config().max_sequence;
    for (count, limit, max) in [(385, "max_tokens", 384), (25, "encoder max_sequence", sequence)] {
        let doc = document(&vec!["a"; count], Some(count));
        let error = GlinerAnnotator::new(model.clone(), schema.clone())
            .annotate((doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), doc.get::<Sentences>()))
            .err()
            .unwrap();
        // The limit and two counts, which a server passes on (#2125); no
        // text of the document.
        let turbo_analysis::Error::OverLimit { annotator, limit: named, max: at_most, got } = error else {
            panic!("{error}");
        };
        assert_eq!((annotator, named, at_most), (GlinerAnnotator::ID, limit, max));
        assert!(got > max, "{got} > {max}");
        assert_eq!(turbo_analysis::error::known_limit(named), Some(limit));
    }
}

#[test]
fn invalid_sentence_ownership_and_utf8_are_rejected() {
    let model = boundaries::model();
    let schema = schema(Decode::Flat);
    let doc = document(&["Zoë", "🙂"], None);
    let view = doc.get::<View>().unwrap();
    let tokens = doc.get::<Tokens>().unwrap();
    let check =
        |spans| String::from(pack_windows(&model, &schema, view, tokens, Some(&Sentences { spans })).err().unwrap());
    for (a, b) in [(1, 9), (0, 3), (0, 4), (0, 10)] {
        let mut spans = Spans::new(view.id());
        spans.push(Span::new(a, b));
        assert!(!check(spans).is_empty());
    }
    assert!(check(Spans::new(turbo_analysis::ViewId(1))).contains("input view"));
    assert!(check(Spans::new(view.id())).contains("outside supplied sentences"));
    let doc = document(&["a", "b"], Some(1));
    let original = doc.get::<Tokens>().unwrap();
    let mut spans = Spans::new(doc.get::<View>().unwrap().id());
    let (a, b) = original.spans.columns();
    for (&a, &b) in a.iter().zip(b) {
        spans.push(Span::new(a, b));
    }
    let bad = Tokens { spans, sentence: Some(vec![Ix::new(0), Ix::new(0)]) };
    let mismatch = pack_windows(&model, &schema, doc.get::<View>().unwrap(), &bad, doc.get::<Sentences>());
    assert!(String::from(mismatch.err().unwrap()).contains("sentence index mismatch"));
}

#[test]
fn indivisible_token_and_prompt_overflow_are_named_errors() {
    let model = boundaries::model_with_sequence(8);
    let schema = ExtractionSchema::new(vec!["a".into()], 0.0, Decode::Flat).unwrap();
    let doc = document(&["a", "a a"], None);
    let error =
        pack_windows(&model, &schema, doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), None).err().unwrap();
    assert!(matches!(error, Refusal::Sequence { max: 8, got } if got > 8), "{error:?}");
    let crowded = ExtractionSchema::new(vec!["a".into(), "b".into()], 0.0, Decode::Flat).unwrap();
    let error =
        pack_windows(&model, &crowded, doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), None).err().unwrap();
    // The labels fill the sequence on their own: no text fits, however short.
    assert!(matches!(error, Refusal::Prompt { max: 8, got } if got > 8), "{error:?}");
}

#[test]
fn annotation_batch_matches_separate_documents_across_multiple_windows() {
    let model = boundaries::model();
    let a = GlinerAnnotator::new(model, schema(Decode::Nested));
    let docs = [document(&vec!["Zoë"; 64], Some(4)), document(&["Paris", "🙂"], Some(2)), document(&[], None)];
    let bad = Tokens { spans: Spans::new(turbo_analysis::ViewId(99)), sentence: None };
    let inputs: Vec<_> =
        docs.iter().map(|d| (d.get::<View>().unwrap(), d.get::<Tokens>().unwrap(), d.get::<Sentences>())).collect();
    let expected: Vec<_> = inputs.iter().map(|&i| a.annotate(i).unwrap()).collect();
    let mut batch = inputs.clone();
    batch.insert(1, (inputs[0].0, &bad, None));
    let mut actual = a.annotate_batch(batch);
    assert!(actual.remove(1).is_err());
    for (got, (entities, decisions)) in actual.into_iter().zip(expected) {
        let (ge, gd) = got.unwrap();
        assert_eq!(ge.spans.columns(), entities.spans.columns());
        assert_eq!(ge.tokens, entities.tokens);
        assert_eq!(ge.kind, entities.kind);
        assert_eq!(ge.score, entities.score);
        assert_eq!(gd.logits, decisions.logits);
        assert_eq!(gd.threshold, decisions.threshold);
    }
    assert!(a.annotate_batch(Vec::new()).is_empty());
}

#[test]
fn token_windows_keep_global_spans_across_an_oversized_sentence() {
    let model = boundaries::model();
    let doc = document(&["Zoë"; 80], Some(80));
    let view = doc.get::<View>().unwrap();
    let tokens = doc.get::<Tokens>().unwrap();
    let schema = schema(Decode::Flat);
    let strict = GlinerAnnotator::new(model.clone(), schema.clone());
    let tokenwise = GlinerAnnotator::new(model, schema.with_token_windows(true));
    assert_ne!(strict.config_hash(), tokenwise.config_hash());
    let (expected, _) = strict.annotate((view, tokens, None)).unwrap();
    let (actual, _) = tokenwise.annotate((view, tokens, doc.get::<Sentences>())).unwrap();
    assert!(!expected.is_empty());
    assert_eq!(actual.spans.columns(), expected.spans.columns());
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!(actual.kind, expected.kind);
    assert_eq!(actual.score, expected.score);
}

#[test]
fn incremental_cache_distinguishes_effective_encoder_and_projection() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
    let mut doc = document(&["Zoë", "Paris"], None);
    let build = |artifact: &str, projection: Option<&str>| {
        let mut model = Model::open_on(
            &fixture,
            &turbo_analysis_embed::EncoderOptions { device: turbo_analysis_embed::Device::Cpu, ..Default::default() },
            config(),
            include_bytes!("../tests/fixtures/heads.safetensors"),
            include_bytes!("../../../testdata/sentencepiece/unigram-identity.model"),
            boundaries::model().identity().clone(),
        )
        .unwrap();
        let crate::Backend::Table(table, _) = &mut model.encoder else { unreachable!() };
        table.artifact_sha256 = artifact.into();
        model.calibrated_projection_sha256 = projection.map(str::to_owned);
        Analyzer::builder()
            .given(Key::<Tokens>::DEFAULT)
            .step(Bound::new(GlinerAnnotator::new(std::sync::Arc::new(model), schema(Decode::Flat))))
            .build()
            .unwrap()
    };
    let first = build("encoder-a", None);
    assert_eq!(first.analyze_incremental(&mut doc).unwrap().stages_run, 1);
    assert_eq!(first.analyze_incremental(&mut doc).unwrap().stages_skipped, 1);
    let second = build("encoder-b", None);
    assert_eq!(second.analyze_incremental(&mut doc).unwrap().stages_run, 1);
    assert_eq!(second.analyze_incremental(&mut doc).unwrap().stages_skipped, 1);
    let fitted = build("encoder-b", Some("projection"));
    assert_eq!(fitted.analyze_incremental(&mut doc).unwrap().stages_run, 1);
    assert_eq!(fitted.analyze_incremental(&mut doc).unwrap().stages_skipped, 1);
}

#[test]
fn centered_windows_keep_single_window_predictions_and_source_coordinates() {
    let plain = boundaries::model();
    let mut centered = boundaries::model();
    std::sync::Arc::get_mut(&mut centered).unwrap().window_policy = crate::hailo_projection::WindowPolicy::Centered;
    let mut confirmed = boundaries::model();
    std::sync::Arc::get_mut(&mut confirmed).unwrap().window_policy = crate::hailo_projection::WindowPolicy::ConfirmTies;
    let words: Vec<_> = ["Zoë", "🙂", "a", "b"].into_iter().cycle().take(80).collect();
    for mode in [Decode::Flat, Decode::Nested] {
        for (count, threshold) in [(0, 0.0), (4, 0.0), (80, 0.0), (80, 1.0)] {
            let s = ExtractionSchema::new(vec!["person".into(), "place".into()], threshold, mode).unwrap();
            let direct = GlinerAnnotator::new(plain.clone(), s.clone().with_token_windows(true));
            let rescore = GlinerAnnotator::new(centered.clone(), s.clone().with_token_windows(true));
            let tied = GlinerAnnotator::new(confirmed.clone(), s.clone().with_token_windows(true));
            assert_ne!(tied.config_hash(), rescore.config_hash());
            assert_ne!(tied.config_hash(), direct.config_hash());
            assert_ne!(direct.config_hash(), rescore.config_hash());
            assert_eq!(direct.model(), rescore.model());
            assert_eq!(
                GlinerAnnotator::new(plain.clone(), s.clone()).config_hash(),
                GlinerAnnotator::new(centered.clone(), s).config_hash()
            );
            let doc = document(&words[..count], None);
            let view = doc.get::<View>().unwrap();
            let tokens = doc.get::<Tokens>().unwrap();
            let run = |a: &GlinerAnnotator| a.annotate((view, tokens, None)).unwrap();
            let (entities, decisions) = run(&rescore);
            if count <= 4 {
                let (standard, original) = run(&direct);
                let (same, same_decisions) = run(&tied);
                assert_eq!(same.content_hash(), standard.content_hash());
                assert_eq!(same_decisions.logits, original.logits);
                assert_eq!(entities.content_hash(), standard.content_hash());
                assert_eq!(decisions.logits, original.logits);
            }
            if count > 0 && threshold == 0.0 {
                assert!(!entities.score.is_empty());
            }
            if threshold == 1.0 {
                assert!(entities.score.is_empty());
            }
            assert_eq!(entities.score.len(), decisions.logits.len());
            let (start, end) = tokens.spans.columns();
            let (a, b) = entities.spans.columns();
            let mut seen = std::collections::BTreeSet::new();
            for (i, span) in entities.tokens.iter().enumerate() {
                let (lo, hi) = (span.start.get(), span.end.get());
                assert_eq!((a[i], b[i]), (start[lo], end[hi - 1]));
                assert!(seen.insert((lo, hi)));
                assert!(entities.score[i] >= f64::from(threshold));
                assert!(view.text().get(a[i] as usize..b[i] as usize).is_some());
            }
        }
    }
}

#[test]
fn verifying_only_selected_windows_agrees_with_full_document_decoding() {
    use crate::{hailo_projection::WindowPolicy, heads::Work, output::predict};
    let doc = document(&vec!["Zoë"; 64], None);
    let view = doc.get::<View>().unwrap();
    let tokens = doc.get::<Tokens>().unwrap();
    for policy in [WindowPolicy::Direct, WindowPolicy::Centered, WindowPolicy::ConfirmTies] {
        for mode in [Decode::Flat, Decode::Nested] {
            let mut model = std::sync::Arc::try_unwrap(boundaries::model()).ok().unwrap();
            model.window_policy = policy;
            let schema = schema(mode).with_token_windows(true);
            let windows = pack_windows(&model, &schema, view, tokens, None).unwrap();
            assert!(windows.len() >= 3);
            let selected: Vec<_> = (0..windows.len()).map(|i| i % 2 == 1).collect();
            let mut work = Work::default();
            let full = predict(&model, &schema, &windows, &mut work, None).unwrap();
            let expected: Vec<_> =
                full.into_iter().filter(|c| selected[windows.partition_point(|w| w.tokens.end <= c.start)]).collect();
            assert!(!expected.is_empty());
            assert_eq!(predict(&model, &schema, &windows, &mut work, Some(&selected)).unwrap(), expected);
        }
    }
}

#[test]
fn verification_accepts_overlapping_source_offsets_and_has_its_own_cache_key() {
    let model = boundaries::model();
    let original = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.0, Decode::Nested)
        .unwrap()
        .with_token_windows(true);
    let checked =
        GlinerAnnotator::new(model.clone(), original.clone().with_english_mention_verification(true).unwrap());
    let plain = GlinerAnnotator::new(model, original);
    assert_ne!(checked.config_hash(), plain.config_hash());
    let doc = Document::new("I");
    let view = doc.get::<View>().unwrap();
    let mut spans = Spans::new(view.id());
    for _ in 0..2 {
        spans.push(Span::new(0, 1));
    }
    let tokens = Tokens { spans, sentence: None };
    let (all, _) = plain.annotate((view, &tokens, None)).unwrap();
    assert!(all.tokens.iter().any(|t| t.start.get() == 1));
    let (verified, decisions) = checked.annotate((view, &tokens, None)).unwrap();
    assert_eq!(verified.len(), decisions.len());
}

fn fixture_mentions(
    words: &[&str],
    size: usize,
    policy: crate::hailo_projection::WindowPolicy,
    verify: bool,
) -> Vec<(usize, usize, String, f64)> {
    let doc = document(words, None);
    let mut m = std::sync::Arc::try_unwrap(boundaries::model_with_sequence(size)).ok().unwrap();
    m.window_policy = policy;
    let schema = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.4, Decode::Flat)
        .unwrap()
        .with_token_windows(true)
        .with_english_mention_verification(verify)
        .unwrap();
    let a = GlinerAnnotator::new(std::sync::Arc::new(m), schema);
    let (e, decisions) = a.annotate((doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), None)).unwrap();
    assert_eq!(e.len(), decisions.len());
    e.tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.start.get(), t.end.get(), e.kinds.label(e.kind[i]).to_string(), e.score[i]))
        .collect()
}

#[test]
fn confirming_tied_windows_changes_the_decoded_tail() {
    use crate::hailo_projection::WindowPolicy::{Centered, ConfirmTies};
    // Four words fit. At the right boundary the tied alternative gives
    // each final word a stronger score than the owner's two-word span.
    let words = ["a"; 6];
    let owner = fixture_mentions(&words, 17, Centered, false);
    let confirmed = fixture_mentions(&words, 17, ConfirmTies, false);
    let tail = |mentions: &[(usize, usize, String, f64)]| {
        mentions.iter().filter(|m| m.0 >= 4).map(|m| (m.0, m.1)).collect::<Vec<_>>()
    };
    assert_eq!(tail(&owner), [(4, 6)]);
    assert_eq!(tail(&confirmed), [(4, 5), (5, 6)]);
    assert_eq!(&owner[..4], &confirmed[..4]);
}

#[test]
fn english_verification_withdraws_only_challenged_mentions() {
    use crate::hailo_projection::WindowPolicy::Direct;
    // The tiny checkpoint proposes the same positions in each sentence.
    // Change the cues, and check every retained label, span and score.
    for (words, withdrawn) in
        [(["I", "met", "Ada", "in", "Paris"], (0, 1)), (["Ada", "arrived", "before", "Easter", "Sunday"], (3, 5))]
    {
        let mut expected = fixture_mentions(&words, 19, Direct, false);
        for span in [(0, 1), (2, 3), (3, 5)] {
            assert!(expected.iter().any(|m| (m.0, m.1) == span && m.2 == "person"));
        }
        expected.retain(|m| (m.0, m.1) != withdrawn);
        assert_eq!(fixture_mentions(&words, 19, Direct, true), expected);
    }
}

#[test]
fn document_wide_verification_keeps_batch_order_across_a_refused_input() {
    let mut model = boundaries::model();
    std::sync::Arc::get_mut(&mut model).unwrap().window_policy = crate::hailo_projection::WindowPolicy::Centered;
    let schema = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.4, Decode::Flat)
        .unwrap()
        .with_token_windows(true)
        .with_english_mention_verification(true)
        .unwrap();
    let annotator = GlinerAnnotator::new(model, schema);
    let docs = [document(&["he", "Paris", "after", "May"].repeat(18), None), document(&["Zoë"], None)];
    let bad = Tokens { spans: Spans::new(turbo_analysis::ViewId(99)), sentence: None };
    let inputs: Vec<_> = docs.iter().map(|d| (d.get::<View>().unwrap(), d.get::<Tokens>().unwrap(), None)).collect();
    let batch = vec![inputs[0], (inputs[0].0, &bad, None), inputs[1]];
    let mut actual = annotator.annotate_batch(batch);
    assert_eq!(actual.len(), 3);
    assert!(actual.remove(1).is_err());
    for (res, input) in actual.into_iter().zip(inputs) {
        let (entities, decisions) = res.unwrap();
        let (single, scores) = annotator.annotate(input).unwrap();
        assert_eq!(entities.content_hash(), single.content_hash());
        assert_eq!(decisions.logits, scores.logits);
    }
}

#[test]
fn centered_withdraws_mentions_from_a_short_source_window() {
    use crate::hailo_projection::WindowPolicy::{Centered, Direct};
    // The final two words score above 0.49339 alone. With the left context
    // restored, every score in the four-word window falls below 0.493382.
    let doc = document(&["a"; 6], None);
    let input = (doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), None);
    let schema = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.493386, Decode::Flat)
        .unwrap()
        .with_token_windows(true);
    let run = |policy| {
        let mut model = boundaries::model_with_sequence(17);
        std::sync::Arc::get_mut(&mut model).unwrap().window_policy = policy;
        let (entities, _) = GlinerAnnotator::new(model, schema.clone()).annotate(input).unwrap();
        entities.tokens.iter().map(|t| (t.start.get(), t.end.get())).collect::<Vec<_>>()
    };
    assert_eq!(run(Direct), [(4, 5), (5, 6)]);
    assert!(run(Centered).is_empty());
}

#[test]
fn confirmation_caps_the_alternative_before_decoding_and_respects_kept_spans() {
    use crate::{hailo_projection::WindowPolicy, heads::Work};
    let mut model = boundaries::model_with_sequence(17);
    std::sync::Arc::get_mut(&mut model).unwrap().window_policy = WindowPolicy::ConfirmTies;
    let schema = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.4, Decode::Flat)
        .unwrap()
        .with_token_windows(true);
    let words = ["a"; 6];
    let doc = document(&words, None);
    let windows =
        pack_windows(&model, &schema, doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), None).unwrap();
    assert_eq!(windows.iter().map(|w| w.tokens.clone()).collect::<Vec<_>>(), [0..4, 4..6]);

    // For word 4, both 2..6 and 3..6 have one word of context on the
    // shorter side. Put the first-pass score between their real scores.
    // Dropping the confirmation entirely would then be wrong too.
    let location = |left| {
        let p = model.pack(&words[left..], &schema).unwrap();
        model
            .score_packed(&p, &schema)
            .unwrap()
            .into_iter()
            .find(|c| (c.start + left, c.end + left, c.label) == (4, 5, 1))
            .unwrap()
    };
    let owner = location(2);
    let alternative = location(3);
    let logit = (owner.logit + alternative.logit) / 2.0;
    let prior = Candidate { start: 0, end: 1, label: 1, logit, score: 1.0 / (1.0 + (-logit).exp()) };
    assert!(owner.score < prior.score && prior.score < alternative.score);
    let rescore =
        |tail| crate::centered::score(&model, &schema, &windows, &mut Work::default(), vec![vec![], tail]).unwrap();
    assert_eq!(rescore(vec![prior.clone()]), [Candidate { start: 4, end: 5, ..prior.clone() }]);

    // Keeping a confident two-word person must also exclude the otherwise
    // accepted one-word location inside it, even in the confirmation pass.
    let kept = Candidate { start: 0, end: 2, label: 0, logit: 3.0, score: 1.0 / (1.0 + (-3.0_f32).exp()) };
    assert_eq!(rescore(vec![prior, kept.clone()]), [Candidate { start: 4, end: 6, ..kept }]);
}

#[test]
fn calendar_prompt_does_not_repack_an_unrelated_large_token() {
    let large = "\u{a0}x".repeat(11);
    let doc = document(&[&large, "met", "before", "Ada"], None);
    let view = doc.get::<View>().unwrap();
    let tokens = doc.get::<Tokens>().unwrap();
    let schema = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.0, Decode::Nested)
        .unwrap()
        .with_token_windows(true);
    let model = boundaries::model_with_sequence(32);
    let plain = GlinerAnnotator::new(model.clone(), schema.clone());
    let checked = GlinerAnnotator::new(model, schema.with_english_mention_verification(true).unwrap());
    let (all, _) = plain.annotate((view, tokens, None)).unwrap();
    assert!(all.tokens.iter().any(|t| t.start.get() == 3));
    let (verified, _) = checked.annotate((view, tokens, None)).unwrap();
    assert!(verified.tokens.iter().any(|t| t.start.get() == 0));

    // A challenged name that cannot fit even alone must give a real
    // size error, never an unverified vote or a silent withdrawal.
    let doc = document(&["before", &large], None);
    let input = (doc.get::<View>().unwrap(), doc.get::<Tokens>().unwrap(), None);
    assert!(plain.annotate(input).is_ok());
    assert!(matches!(checked.annotate(input), Err(turbo_analysis::Error::OverLimit { max: 32, got: 34, .. })));
}

#[test]
fn calendar_checks_the_whole_name_when_the_longer_prompt_moves_a_boundary() {
    let words = ["before", "Ada", "Lovelace"];
    let doc = document(&words, None);
    let view = doc.get::<View>().unwrap();
    let tokens = doc.get::<Tokens>().unwrap();
    let schema = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.0, Decode::Nested)
        .unwrap()
        .with_token_windows(true);
    let run = |size, verify| {
        let encoder = turbo::deberta::Encoder::from_safetensors(
            turbo::deberta::Config {
                heads: 4,
                intermediate: 64,
                vocabulary: 30522,
                max_sequence: size,
                max_relative_positions: 512,
                ..ec()
            },
            include_bytes!("../../../testdata/tiny-deberta-bundle/weights/model.safetensors"),
        )
        .unwrap();
        let model = Model::new(
            encoder,
            Config { entity_token: 30000, separator_token: 30001, cls_token: 101, eos_token: 102, ..config() },
            include_bytes!("../tests/fixtures/heads.safetensors"),
            include_bytes!("../../../testdata/sentencepiece/unigram-identity.model"),
            boundaries::model().identity().clone(),
        )
        .unwrap();
        let a = GlinerAnnotator::new(
            std::sync::Arc::new(model),
            schema.clone().with_english_mention_verification(verify).unwrap(),
        );
        let (e, _) = a.annotate((view, tokens, None)).unwrap();
        e.tokens.iter().enumerate().find_map(|(i, t)| {
            (t.start.get() == 1 && t.end.get() == 3 && e.kinds.label(e.kind[i]) == "person").then_some(e.score[i])
        })
    };
    let original = run(25, false).expect("primary name");
    assert_eq!(run(29, true), Some(original));
    assert_eq!(run(25, true), Some(original));
}

#[test]
fn another_calendar_check_cannot_change_the_vote_for_may() {
    use crate::hailo_projection::WindowPolicy::Direct;
    // The fixture gives "with" and "before" identical pieces. Only the
    // latter asks for a second check on Ada, whose window includes May.
    let may = |first, check| {
        let words = [first, "Ada", "after", "May", "in", "Rome"];
        fixture_mentions(&words, 22, Direct, check).into_iter().find(|m| (m.0, m.1) == (3, 4))
    };
    let vote = may("with", true).expect("May alone");
    assert_eq!(may("before", false), Some(vote.clone()));
    assert_eq!(may("before", true), Some(vote));
}
