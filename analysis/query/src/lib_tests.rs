use turbo_analysis::{Analyzer, Document};
use turbo_analysis_layers::Sentences;

fn sentences_of(text: &str) -> Vec<(u32, u32)> {
    let analyzer = Analyzer::builder().add(crate::QueryTokenizer::new("eng")).build().unwrap();
    let mut docs = vec![Document::new(text)];
    analyzer.run(&mut docs).remove(0).unwrap();
    docs[0].get::<Sentences>().unwrap().spans.iter().map(|(_, s)| (s.start, s.end)).collect()
}

#[test]
fn unicode_edge_whitespace_takes_the_detector_path() {
    // "hello" is bytes 0..5 once any edge whitespace is trimmed.
    assert_eq!(sentences_of("hello"), vec![(0, 5)]);
    assert_eq!(sentences_of("hello\u{3000}"), vec![(0, 5)]);
    assert_eq!(sentences_of("\u{00A0}hello"), vec![(2, 7)]);
    assert_eq!(sentences_of("hello\u{000B}"), vec![(0, 5)]);
    assert_eq!(sentences_of("\u{2003}hello\u{2003}"), vec![(3, 8)]);
}

#[test]
fn query_quantity_extractor_accepts_the_long_units() {
    // Guards the silent fallback in query_quantity_extractor: if
    // with_units ever refuses the constant list, the spelled-out
    // units stop extracting instead of falling back unnoticed.
    let extractor = crate::query_quantity_extractor(turbo_analysis_layers::NumberNotation::LatinUs);
    let units: Vec<&str> = extractor.units().collect();
    assert!(units.contains(&"kilometers") && units.contains(&"milliseconds"), "{units:?}");
    assert!(units.len() > turbo_numeric::DEFAULT_UNITS.len());
}

#[test]
fn standalone_zone_is_evidence_but_not_a_temporal_filter() {
    use turbo_analysis::{Bound, Key};
    use turbo_analysis_layers::{TimeKind, Times};
    use turbo_grammar::{TimeAnnotator, time::zone::Region};

    for (text, annotator, key) in [
        ("Pacific time", TimeAnnotator::english(), Key::<Times>::DEFAULT),
        ("Zona horaria: PT", TimeAnnotator::spanish(), Key::<Times>::named(crate::extract::ES_TIMES)),
    ] {
        let step = Bound::new(annotator.with_time_zones(Region::NorthAmerica)).write(0, key.name);
        let mut doc = Document::new(text);
        Analyzer::builder().step(step).build().unwrap().run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
        let times = doc.get_key(&key).unwrap();
        assert_eq!(times.kind, [TimeKind::TimeZone], "{text}");
        let zone = times.get(times.spans.iter().next().unwrap().0);
        assert_eq!((zone.timex, zone.start, zone.end, zone.duration_ms), ("-08:00", None, None, None));
        let query = crate::extract::extract_query_analysis(&doc).unwrap();
        assert_eq!(query.temporal_filters().count(), 0, "{text}: {:?}", query.filters);
    }
}

#[test]
fn ordinary_temporal_filters_survive_alongside_a_zone() {
    use turbo_analysis_layers::{DateTime, TimeKind, Times};
    use turbo_grammar::{TimeAnnotator, time::zone::Region};

    let reference = DateTime::parse("2024-01-08T12:00").unwrap();
    let zoned = TimeAnnotator::english().with_reference(reference).with_time_zones(Region::NorthAmerica);
    // A zone and one mention of every other kind, which each stay a filter.
    let text = "UTC; tomorrow; next week; 3pm PDT; 3 minutes; tomorrow 8am; 5 to 6pm; Monday 8-9am; every Monday; every Monday at 9am Pacific time";
    let mut doc = Document::new(text);
    Analyzer::builder().add(zoned).build().unwrap().run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    assert!(doc.get::<Times>().unwrap().kind.contains(&TimeKind::TimeZone));
    let query = crate::extract::extract_query_analysis(&doc).unwrap();
    let rows: Vec<_> = query
        .temporal_filters()
        .map(|(f, t)| {
            assert_eq!(&doc.source()[f.span.range()], f.surface);
            (f.surface.as_str(), t.kind, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
        })
        .collect();
    let local = |s| DateTime::parse(s).unwrap().local_seconds();
    assert_eq!(
        rows,
        [
            (
                "tomorrow",
                TimeKind::Date,
                Some(local("2024-01-09T00:00")),
                Some(local("2024-01-10T00:00")),
                Some(86_400_000)
            ),
            (
                "next week",
                TimeKind::DateRange,
                Some(local("2024-01-15T00:00")),
                Some(local("2024-01-22T00:00")),
                Some(604_800_000)
            ),
            ("3pm PDT", TimeKind::Time, Some(54_000), Some(57_600), Some(3_600_000)),
            ("3 minutes", TimeKind::Duration, None, None, Some(180_000)),
            (
                "tomorrow 8am",
                TimeKind::DateTime,
                Some(local("2024-01-09T08:00")),
                Some(local("2024-01-09T09:00")),
                Some(3_600_000)
            ),
            ("5 to 6pm", TimeKind::TimeRange, Some(61_200), Some(64_800), Some(3_600_000)),
            (
                "Monday 8-9am",
                TimeKind::DateTimeRange,
                Some(local("2024-01-08T08:00")),
                Some(local("2024-01-08T09:00")),
                Some(3_600_000)
            ),
            ("every Monday", TimeKind::Set, None, None, None),
            ("every Monday at 9am Pacific time", TimeKind::Set, None, None, None),
        ]
    );
    assert_eq!(query.temporal_filters().find(|(_, t)| t.kind == TimeKind::Time).unwrap().1.value_text, "T15-07:00");
}

#[test]
fn ordered_step_expects_the_provenance_it_stores() {
    use turbo_analysis::{Key, annotate::Step};
    use turbo_analysis_layers::Money;
    use turbo_grammar::GRAMMAR;
    use turbo_tokenize::SimpleTokenizer;

    let step = crate::OrderedStep {
        inner: crate::QueryGrammarAnnotator::english().bound(),
        after: Some(Key::<Sentences>::DEFAULT.id()),
        skip_when: None,
    };
    let mut doc = Document::new("twenty dollars");
    Analyzer::builder()
        .add(turbo_sentdetect::RuleSentenceDetector::new("en"))
        .add(SimpleTokenizer::default())
        .build()
        .unwrap()
        .run(std::slice::from_mut(&mut doc))
        .remove(0)
        .unwrap();
    // The scheduling-only `after` layer is on the document, as it is in the
    // query profile, and must not enter the provenance the step expects.
    assert!(doc.present(Key::<Sentences>::DEFAULT.id()));
    let expected = step.expected_provenance(&doc);
    let out = step.compute(std::slice::from_ref(&doc));
    let mut status = [Ok(())];
    step.store(out, std::slice::from_mut(&mut doc), &mut status);
    assert!(status[0].is_ok());
    let stored = doc.provenance(Key::<Money>::named(GRAMMAR).id()).unwrap();
    assert_eq!(&expected, stored);
    assert_eq!(step.version(), stored.version);
}

#[test]
fn ordered_step_forwards_step_metadata_and_non_cacheable_execution() {
    use turbo_analysis::{
        Annotator, Bound, Execution, Key, Locality, Refs, Span, Spans, StageCacheStatus, View, annotate::Step,
    };

    struct NonCacheableAnnotator;

    impl Annotator for NonCacheableAnnotator {
        const ID: &'static str = "test:ordered-step-forwarding";
        type Reads = (View,);
        type Writes = (Sentences,);

        fn annotate(&self, (view,): Refs<'_, Self>) -> Result<Self::Writes, turbo_analysis::Error> {
            let mut sentences = Sentences { spans: Spans::new(view.id()) };
            if !view.text().is_empty() {
                sentences.spans.push(Span::new(0, view.text().len() as u32));
            }
            Ok((sentences,))
        }

        fn is_cacheable(&self) -> bool {
            false
        }

        fn locality(&self) -> Locality {
            Locality::Partition(Key::<Sentences>::DEFAULT.id())
        }

        fn cost_hint(&self) -> u32 {
            42
        }

        fn execution(&self) -> Option<Execution> {
            Some(Execution { backend: "test".into(), device: "cpu".into(), precision: "f32".into() })
        }
    }

    let expected_locality = Locality::Partition(Key::<Sentences>::DEFAULT.id());
    let expected_execution = Execution { backend: "test".into(), device: "cpu".into(), precision: "f32".into() };
    let step = crate::OrderedStep { inner: Bound::new(NonCacheableAnnotator), after: None, skip_when: None };

    assert!(!step.is_cacheable());
    assert_eq!(step.locality(), expected_locality);
    assert_eq!(step.cost_hint(), 42);
    assert_eq!(step.execution().as_ref(), Some(&expected_execution));
    let splicers = step.splicers();
    assert_eq!(splicers.len(), 1);
    assert!(splicers[0].is_some());

    let analyzer = Analyzer::builder().step(step).build().unwrap();
    let mut doc = Document::new("hello world");
    let first = analyzer.analyze_incremental(&mut doc).unwrap();
    assert_eq!(first.step(NonCacheableAnnotator::ID).unwrap().cache_status, StageCacheStatus::Executed);
    let second = analyzer.analyze_incremental(&mut doc).unwrap();
    assert_eq!(second.step(NonCacheableAnnotator::ID).unwrap().cache_status, StageCacheStatus::Executed);
}
