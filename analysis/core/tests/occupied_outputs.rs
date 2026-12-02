//! Ordinary runs may mask optional reads, but a supplied layer still owns its output key.
use std::sync::atomic::{AtomicBool, Ordering};
use turbo_analysis::{Analyzer, Annotator, Bound, Document, Error, Key, Provenance, export::export};
use turbo_analysis_layers::{Language, Strs, export::codecs};

fn language(value: &str) -> Language {
    let mut code = Strs::default();
    code.push(value);
    Language { code, score: vec![1.0] }
}

struct Own;
impl Annotator for Own {
    const ID: &'static str = "test:own";
    type Reads = (Option<Language>, Option<Language>);
    type Writes = (Language,);
    fn annotate(&self, _: (Option<&Language>, Option<&Language>)) -> Result<(Language,), Error> {
        Ok((language("fr"),))
    }
}

struct Later;
impl Annotator for Later {
    const ID: &'static str = "test:later";
    type Reads = (Language,);
    type Writes = (Language,);
    fn annotate(&self, _: (&Language,)) -> Result<(Language,), Error> {
        Ok((language("es"),))
    }
}

fn own() -> Bound<Own> {
    Bound::new(Own).read(0, "x").read(1, "y").write(0, "x")
}

fn input(complete: bool, with_y: bool) -> Document {
    let mut doc = Document::new("hello");
    let x = Key::<Language>::named("x");
    let by = Provenance::by("test:input");
    if complete {
        doc.add(&x, language("de"), by.clone()).unwrap();
    } else {
        doc.skip(x.id(), "supplied".into(), by.clone()).unwrap();
    }
    if with_y {
        doc.add(&Key::named("y"), language("nl"), by.clone()).unwrap();
    }
    doc.add(&Key::named("sibling"), language("it"), by).unwrap();
    doc
}

fn bytes(doc: &Document) -> Vec<u8> {
    export(doc, &codecs()).unwrap().to_bytes().unwrap()
}

fn check_modes(a: &Analyzer, docs: &[Document]) {
    let key = Key::<Language>::named("x").id();
    for mode in ["sequential", "staged", "pooled", "progressive"] {
        let mut batch = docs.to_vec();
        batch.push(Document::new("empty"));
        let results = match mode {
            "sequential" => a.run_sequential(&mut batch),
            "staged" => a.run_staged(&mut batch),
            "pooled" => a.run_with_workers(&mut batch, 2),
            "progressive" => a.run_progressive(&mut batch, &AtomicBool::new(false), |_| {}),
            _ => unreachable!(),
        };
        for ((before, after), result) in docs.iter().zip(&batch).zip(results.iter()) {
            assert_eq!(result, &Err(Error::Duplicate(key)), "{mode}");
            assert_eq!(bytes(after), bytes(before), "{mode}: status, value, provenance and layer order");
        }
        assert_eq!(results.last(), Some(&Ok(())), "{mode}");
        assert_eq!(batch.last().unwrap().get_key(&Key::named("x")).map(Language::best), Some(Some(("fr", 1.0))));
    }
}

#[test]
fn an_occupied_self_read_output_is_refused_per_document() {
    let a = Analyzer::builder().step(own()).build().unwrap();
    check_modes(&a, &[input(false, false), input(true, false)]);
}

#[test]
fn restoring_multiple_hidden_inputs_preserves_their_original_order() {
    let a = Analyzer::builder().step(own()).step(Bound::new(Later).read(0, "x").write(0, "y")).build().unwrap();
    check_modes(&a, &[input(false, true), input(true, true)]);
}

#[test]
fn progressive_cancellation_exposes_the_preserved_input_in_the_first_event() {
    let a = Analyzer::builder().step(own()).step(Bound::new(Later).read(0, "x").write(0, "y")).build().unwrap();
    let mut docs = [input(true, false)];
    let before = bytes(&docs[0]);
    let cancel = AtomicBool::new(false);
    let mut events = 0;
    let results = a.run_progressive(&mut docs, &cancel, |event| {
        events += 1;
        assert_eq!(event.timing.step_id, Own::ID);
        assert_eq!(bytes(&event.docs[0]), before);
        cancel.store(true, Ordering::Relaxed);
    });
    assert_eq!(events, 1);
    assert_eq!(results, [Err(Error::Duplicate(Key::<Language>::named("x").id()))]);
    assert_eq!(bytes(&docs[0]), before);
}

struct Partial;
impl Annotator for Partial {
    const ID: &'static str = "test:partial";
    type Reads = (Option<Language>,);
    type Writes = (Language, Language, Language);
    fn annotate(&self, (input,): (Option<&Language>,)) -> Result<Self::Writes, Error> {
        Ok((language(if input.is_some() { "de" } else { "es" }), language("fr"), language("nl")))
    }
}

#[test]
fn a_collision_in_a_tuple_preserves_earlier_outputs_and_marks_remaining_ones_failed() {
    let step = Bound::new(Partial).read(0, "x").write(0, "before").write(1, "x").write(2, "after");
    let a = Analyzer::builder().step(step).build().unwrap();
    let mut expected = None;
    for mode in ["sequential", "staged", "pooled", "progressive"] {
        let mut docs = [input(true, false)];
        let original = export(&docs[0], &codecs()).unwrap();
        let collision = Error::Duplicate(Key::<Language>::named("x").id());
        let results = match mode {
            "sequential" => a.run_sequential(&mut docs),
            "staged" => a.run_staged(&mut docs),
            "pooled" => a.run_with_workers(&mut docs, 2),
            _ => a.run_progressive(&mut docs, &AtomicBool::new(false), |_| {}),
        };
        assert_eq!(results, [Err(collision.clone())], "{mode}");
        let result = export(&docs[0], &codecs()).unwrap();
        assert_eq!(result.layers[..original.layers.len()], original.layers, "{mode}");
        assert_eq!(docs[0].get_key(&Key::named("before")).map(Language::best), Some(Some(("es", 1.0))), "{mode}");
        assert_eq!(
            docs[0].status(Key::<Language>::named("after").id()),
            Some(&turbo_analysis::Status::Failed(collision))
        );
        let actual = bytes(&docs[0]);
        assert_eq!(&actual, expected.get_or_insert_with(|| actual.clone()), "{mode}");
    }
}

#[test]
fn incremental_can_recompute_a_stale_key_after_an_ordinary_refusal() {
    let a = Analyzer::builder().step(own()).build().unwrap();
    let mut doc = input(true, false);
    let x = Key::<Language>::named("x");
    assert_eq!(a.run_staged(std::slice::from_mut(&mut doc)), [Err(Error::Duplicate(x.id()))]);
    assert!(a.analyze_incremental(&mut doc).unwrap().was_executed(Own::ID));
    assert_eq!(doc.get_key(&x).and_then(Language::best), Some(("fr", 1.0)));
    let graph = export(&doc, &codecs()).unwrap();
    let names: Vec<_> = graph.layers.iter().map(|layer| layer.instance.as_str()).collect();
    assert!(names.ends_with(&["sibling", "x"]));
}

#[test]
fn a_conditional_branch_cannot_overwrite_a_masked_input_via_its_working_copy() {
    let branch = turbo_analysis::ConditionalAnnotator::new("always", |_| true, own());
    let a = Analyzer::builder().step(branch).build().unwrap();
    check_modes(&a, &[input(false, false), input(true, false)]);
}

#[test]
fn a_retained_progressive_document_keeps_decoded_bytes_and_releases_the_reservation() {
    use turbo_analysis::{Alignment, Edit, Span, ViewId};

    let alignment = Alignment::from_edits(vec![Edit { parent: Span::new(0, 1), child: Span::new(0, 2) }]).unwrap();
    let mut doc = Document::decoded(vec![0xe9, b'!'], "é!", alignment).unwrap();
    let key = Key::<Language>::named("x");
    doc.add(&key, language("de"), Provenance::by("input")).unwrap();
    let before = bytes(&doc);
    let a = Analyzer::builder().step(own()).build().unwrap();
    let mut saved = None;
    let result = a.run_progressive(std::slice::from_mut(&mut doc), &AtomicBool::new(false), |event| {
        let output = &event.docs[0];
        assert_eq!(output.bytes(), [0xe9, b'!']);
        assert_eq!(output.to_source_bytes(ViewId::SOURCE, Span::new(0, 2)), Span::new(0, 1));
        assert_eq!(bytes(output), before);
        saved = Some(output.clone());
    });
    assert_eq!(result, [Err(Error::Duplicate(key.id()))]);
    let mut saved = saved.unwrap();
    assert!(saved.remove(key.id()));
    saved.add(&key, language("fr"), Provenance::by("later")).unwrap();
    assert_eq!(saved.bytes(), doc.bytes());
    assert_eq!(bytes(&doc), before);
}
