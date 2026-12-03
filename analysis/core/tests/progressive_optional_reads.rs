use std::sync::atomic::AtomicBool;
use turbo_analysis::{
    Alignment, Analyzer, Annotator, Bound, Document, Error, Key, Provenance, Span, View, ViewBuilder,
};
use turbo_analysis_layers::{Language, Strs};

struct First;
impl Annotator for First {
    const ID: &'static str = "probe:first";
    type Reads = (Option<Language>,);
    type Writes = (Language,);
    fn annotate(&self, (optional,): (Option<&Language>,)) -> Result<(Language,), Error> {
        let mut code = Strs::default();
        code.push(if optional.is_some() { "en" } else { "fr" });
        Ok((Language { code, score: vec![1.0] },))
    }
}

struct Second;
impl Annotator for Second {
    const ID: &'static str = "probe:second";
    type Reads = (Language,);
    type Writes = (Language,);
    fn annotate(&self, (_value,): (&Language,)) -> Result<(Language,), Error> {
        Ok((Language { code: Strs::default(), score: vec![] },))
    }
}

#[test]
fn progressive_masks_an_optional_read_from_a_later_stage() {
    let a = Analyzer::builder()
        .step(Bound::new(First).read(0, "second").write(0, "first"))
        .step(Bound::new(Second).read(0, "first").write(0, "second"))
        .build()
        .unwrap();
    let key = Key::<Language>::named("second").id();
    let mut input = Document::new("hello");
    let mut code = Strs::default();
    code.push("de");
    input
        .add(&Key::<Language>::named("second"), Language { code, score: vec![1.0] }, Provenance::by("probe:input"))
        .unwrap();
    let mut staged = [input.clone()];
    let mut pooled = [input.clone()];
    let mut progressive = [input];
    assert_eq!(a.run_staged(&mut staged), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_with_workers(&mut pooled, 2), [Err(Error::Duplicate(key))]);
    assert_eq!(a.run_progressive(&mut progressive, &AtomicBool::new(false), |_| {}), [Err(Error::Duplicate(key))]);
    for docs in [&staged, &pooled, &progressive] {
        assert_eq!(docs[0].get_key(&Key::<Language>::named("first")).unwrap().best(), Some(("fr", 1.0)));
        assert_eq!(docs[0].get_key(&Key::<Language>::named("second")).unwrap().best(), Some(("de", 1.0)));
        assert!(!docs[0].provenance(Key::<Language>::named("first").id()).unwrap().reads.contains(&key));
    }
}

struct FirstView;
impl Annotator for FirstView {
    const ID: &'static str = "probe:first-view";
    type Reads = (View, Option<View>);
    type Writes = (View,);

    fn annotate(&self, (source, optional): (&View, Option<&View>)) -> Result<(View,), Error> {
        assert!(optional.is_none());
        let mut builder = ViewBuilder::new(source.text());
        builder.replace(2, "");
        let (text, alignment) = builder.finish();
        Ok((View::derived(source, text, alignment),))
    }
}

struct SecondView;
impl Annotator for SecondView {
    const ID: &'static str = "probe:second-view";
    type Reads = (View,);
    type Writes = (View,);

    fn annotate(&self, (first,): (&View,)) -> Result<(View,), Error> {
        Ok((View::derived(first, first.text().to_owned(), Alignment::identity()),))
    }
}

fn check_hidden_view_slot(run: impl FnOnce(&Analyzer, &mut [Document]) -> Vec<Result<(), Error>>) {
    let analyzer = Analyzer::builder()
        .step(Bound::new(FirstView).read(1, "second").write(0, "first"))
        .step(Bound::new(SecondView).read(0, "first").write(0, "second"))
        .build()
        .unwrap();
    let first_key = Key::<View>::named("first");
    let second_key = Key::<View>::named("second");
    let mut input = Document::new("  hello");
    let source = input.get_key(&Key::<View>::DEFAULT).unwrap();
    input
        .add(
            &second_key,
            View::derived(source, "  hello".to_owned(), Alignment::identity()),
            Provenance::by("probe:input"),
        )
        .unwrap();
    let input_id = input.get_key(&second_key).unwrap().id();
    let mut docs = [input];
    assert_eq!(run(&analyzer, &mut docs), [Err(Error::Duplicate(second_key.id()))]);

    let doc = &docs[0];
    let first = doc.get_key(&first_key).unwrap();
    let second = doc.get_key(&second_key).unwrap();
    assert_eq!(second.id(), input_id);
    assert_ne!(first.id(), second.id());
    for (view, text, span) in [(first, "hello", Span::new(0, 5)), (second, "  hello", Span::new(2, 7))] {
        assert_eq!(view.text(), text);
        assert_eq!(doc.text(view.id()), text);
        assert_eq!(doc.to_source(view.id(), span), Span::new(2, 7));
        assert_eq!(doc.from_source(view.id(), Span::new(2, 7)), span);
    }
    assert!(!doc.provenance(first_key.id()).unwrap().reads.contains(&second_key.id()));
}

#[test]
fn progressive_preserves_hidden_view_slot() {
    check_hidden_view_slot(|analyzer, docs| analyzer.run_progressive(docs, &AtomicBool::new(false), |_| {}));
}
