use turbo_analysis::{
    Alignment, Analyzer, Annotator, Bound, Document, Error, Key, Provenance, Span, View, ViewBuilder,
};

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
fn staged_preserves_hidden_view_slot() {
    check_hidden_view_slot(Analyzer::run_staged);
}

#[test]
fn pooled_preserves_hidden_view_slot() {
    check_hidden_view_slot(|analyzer, docs| analyzer.run_with_workers(docs, 2));
}

#[test]
fn permanent_removal_reuses_a_nontrailing_slot() {
    let mut doc = Document::new("hello");
    let add = |doc: &mut Document, key: &Key<View>| {
        let source = doc.get_key(&Key::<View>::DEFAULT).unwrap();
        let view = View::derived(source, source.text().to_owned(), Alignment::identity());
        doc.add(key, view, Provenance::by("probe:input")).unwrap();
        doc.get_key(key).unwrap().id()
    };
    let removed = Key::named("removed");
    let retained = Key::named("retained");
    let replacement = Key::named("replacement");
    let removed_id = add(&mut doc, &removed);
    let retained_id = add(&mut doc, &retained);

    assert!(doc.remove(removed.id()));
    assert_eq!(add(&mut doc, &replacement), removed_id);
    assert_eq!(doc.get_key(&retained).unwrap().id(), retained_id);
    assert_eq!(doc.view_count(), 3);

    assert!(doc.remove(replacement.id()));
    assert!(doc.remove(retained.id()));
    assert_eq!(doc.view_count(), 1);
    assert_eq!(add(&mut doc, &replacement), removed_id);
}
