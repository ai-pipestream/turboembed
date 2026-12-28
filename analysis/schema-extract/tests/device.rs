//! GLiNER2 schema extraction with the encoder through the backend table
//! against the CPU encoder (#920): the reduced heads and classifier
//! (width 32) over the tiny DeBERTa-v2 bundle, every instance count equal
//! and every span and label logit within BOUND, on the device the
//! environment names (the relation crate's device_support).

mod common;
#[path = "../../relation/tests/device_support/mod.rs"]
mod device_support;

use device_support::*;
use turbo_analysis::{Annotator as _, Document, Error, Key, Span, Spans, View, ViewId};
use turbo_analysis_layers::Tokens;
use turbo_relation::encoder::{Admitted, RunGate};
use turbo_schema_extract::model::{ExtractError, Scores};
use turbo_schema_extract::schema::Limits;
use turbo_schema_extract::{
    Cardinality, ClassificationTask, EntityType, ExtractionSchema, FieldSpec, Label, SchemaAnnotator, StructureSpec,
};

fn schema() -> ExtractionSchema {
    let entity = |name: &str| EntityType {
        name: name.into(),
        description: None,
        threshold: None,
        cardinality: Cardinality::Repeated,
        checks: Vec::new(),
    };
    let field = |name: &str| FieldSpec {
        name: name.into(),
        description: None,
        threshold: None,
        cardinality: Cardinality::Repeated,
        choices: None,
        checks: Vec::new(),
    };
    ExtractionSchema {
        entities: vec![entity("person"), entity("place")],
        classifications: vec![ClassificationTask {
            name: "tone".into(),
            labels: vec![
                Label { name: "calm".into(), description: None },
                Label { name: "urgent".into(), description: None },
            ],
            multi_label: true,
            threshold: 0.0,
            top_k: None,
        }],
        structures: vec![StructureSpec { name: "venture".into(), fields: vec![field("partner"), field("city")] }],
    }
}

fn reps() -> usize {
    std::env::var("DEVICE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20)
}

#[test]
fn schema_extraction_scores_as_on_the_cpu_encoder() {
    let limits = Limits { max_words: 64, ..Limits::default() };
    let (cpu, on) = (common::on(cpu(), limits), common::on(device(), limits));
    let schema = schema();
    let (mut largest, mut held, mut decoded) = (0f32, Vec::new(), 0usize);
    for _ in 0..reps() {
        for text in TEXTS {
            let (want, got) = (cpu.pass(text, &schema).unwrap(), on.pass(text, &schema).unwrap());
            assert_eq!(want.prompt().ids, got.prompt().ids, "{text}: ids");
            assert_eq!(want.scores().len(), got.scores().len());
            for (t, (a, b)) in want.scores().iter().zip(got.scores()).enumerate() {
                let d = match (a, b) {
                    (Scores::Labels(a), Scores::Labels(b)) => worst(a, b, text),
                    (
                        Scores::Spans { count: c, instances: i, logits: a },
                        Scores::Spans { count: d, instances: j, logits: b },
                    ) => {
                        assert_eq!((c, i), (d, j), "{text}: task {t}: counts");
                        worst(a, b, text)
                    }
                    _ => panic!("{text}: task {t}: scores of different kinds"),
                };
                assert!(d <= BOUND, "{text}: task {t}: logits {d}");
                largest = largest.max(d);
            }
            let (x, y) = (common::rows(&want), common::rows(&got));
            let (x, y): (Vec<&[f32]>, Vec<&[f32]>) =
                (x.iter().map(Vec::as_slice).collect(), y.iter().map(Vec::as_slice).collect());
            held.extend(same_decisions(&x, &y, BOUND, text));
            // Decoded at a threshold half the span scores pass, none at it.
            let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
            let span_scores = want.scores().iter().filter_map(|s| match s {
                Scores::Spans { logits, .. } => Some(logits.iter().map(|&v| sig(v)).collect::<Vec<_>>()),
                Scores::Labels(_) => None,
            });
            let t = midpoint(span_scores.flatten().collect());
            let d = |p| turbo_schema_extract::decode(p, &schema, t, &turbo_schema_extract::decode::Nothing).unwrap();
            let (ea, eb) = (d(&want), d(&got));
            assert_eq!(common::picked(&ea), common::picked(&eb), "{text}: decoded at {t}");
            decoded += ea.entities.iter().map(Vec::len).sum::<usize>() + ea.records.len();
        }
    }
    varied(&held, "schema decisions");
    assert!(decoded > 0, "nothing decoded on either side");
    let x = on.execution().unwrap();
    println!(
        "gliner2 schema extraction on {} {} ({}): {} runs, largest logit difference from the cpu encoder {largest:e}, \
         {} decisions held, {decoded} spans and records decoded alike",
        x.backend,
        x.device,
        x.precision,
        reps(),
        held.len()
    );
}

/// A run gate that gives no run leave, as a host whose queue is full.
struct Shut(i32);

impl RunGate for Shut {
    fn admit(&self) -> Result<Box<dyn Admitted + '_>, turbo::status::Error> {
        Err(turbo::status::Error::new(self.0, "the bulk queue is full"))
    }
}

/// An encoder run the gate refuses with `BUSY` is refused for now, in
/// the model's error and in the annotator's, for a text read in one pass
/// and for one read in windows. Any other refusal is a failure.
#[test]
fn a_pass_the_gate_refuses_for_now_is_busy_up_to_the_annotator() {
    let text = TEXTS[3];
    let doc = Document::new(text);
    let mut spans = Spans::new(ViewId::SOURCE);
    let mut at = 0;
    for word in text.split_whitespace() {
        let start = text[at..].find(word).unwrap() + at;
        spans.push(Span::new(start as u32, (start + word.len()) as u32));
        at = start + word.len();
    }
    let tokens = Tokens { spans, sentence: None };
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let refused = |code: i32, max_words: usize| {
        let mut encoder = device();
        encoder.set_run_gate(std::sync::Arc::new(Shut(code)));
        let extractor = common::on(encoder, Limits { max_words, ..Limits::default() });
        let of_model = extractor.pass(TEXTS[0], &schema()).err().expect("a refused run");
        let annotator = SchemaAnnotator::new(extractor, schema(), 0.0).unwrap();
        let of_annotator = annotator.annotate((view, &tokens, None, None, None, None, None)).err().expect("a refusal");
        (of_model, of_annotator)
    };
    let said = "DeBERTa encoder bundle: no session for the run: the bulk queue is full";

    // 64 words read the text in one pass, 8 in windows.
    for max_words in [64, 8] {
        let (of_model, of_annotator) = refused(turbo::status::BUSY, max_words);
        assert!(matches!(&of_model, ExtractError::Busy(detail) if detail == said), "{of_model}");
        assert_eq!(of_annotator, Error::Busy { annotator: SchemaAnnotator::ID }, "max_words {max_words}");

        let (of_model, of_annotator) = refused(turbo::status::INVALID_STATE, max_words);
        assert!(matches!(&of_model, ExtractError::Model(detail) if detail == said), "{of_model}");
        let detail = format!("model: {said}");
        assert_eq!(of_annotator, Error::Annotator { annotator: SchemaAnnotator::ID, detail }, "max_words {max_words}");
    }
}
