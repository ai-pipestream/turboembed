//! The step that writes country names, beside another step and without one.

use std::sync::Arc;

use turbo_analysis::{
    Analyzer, Annotator, Bound, Document, Key, Provenance, Span, Spans, Tag, TagConcept, TagSet, ViewId,
};
use turbo_analysis_layers::{COUNTRY_NAMES, Entities, PLACE_NAMES, Tokens, least_type_score};
use turbo_geo::{CountryAnnotator, PLACE_SCORE, least_entity_score};
use turbo_tokenize::uax29::UntypedWordTokenizer;

fn rows(doc: &Document) -> Vec<(String, String, f64)> {
    let e = doc.get::<Entities>().unwrap();
    let text = |span: Span| doc.text(ViewId::SOURCE)[span.range()].to_string();
    e.spans.iter().map(|(i, s)| (text(s), e.kinds.label(e.kind[i.get()]).to_string(), e.score[i.get()])).collect()
}

fn row(name: &str, kind: &str, score: f64) -> (String, String, f64) {
    (name.into(), kind.into(), score)
}

/// Runs the step behind `given`, entities of the instance `other` as a name,
/// the index of a label and a score.
fn after(step: CountryAnnotator, text: &str, kinds: Arc<TagSet>, given: &[(&str, u16, f64)]) -> Document {
    let mut doc = Document::new(text);
    let words = Analyzer::builder().add(UntypedWordTokenizer::default()).build().unwrap();
    words.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    let analyzer = Analyzer::builder()
        .given(Key::<Tokens>::DEFAULT)
        .given(Key::<Entities>::named("other"))
        .step(step.after("other"))
        .build()
        .unwrap();
    let mut spans = Spans::new(ViewId::SOURCE);
    for (name, _, _) in given {
        let at = text.find(name).unwrap() as u32;
        spans.push(Span::new(at, at + name.len() as u32));
    }
    let entities = Entities {
        spans,
        tokens: vec![turbo_analysis::IxRange::new(0, 0); given.len()],
        kind: given.iter().map(|g| Tag(g.1)).collect(),
        kinds,
        score: given.iter().map(|g| g.2).collect(),
    };
    doc.add(&Key::named("other"), entities, Provenance::by("test")).unwrap();
    analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
    doc
}

#[test]
fn on_its_own_it_writes_countries_and_nationalities() {
    let text = "The Bank of England sold Australian coal to Japan.";
    let run = |step: CountryAnnotator| {
        let mut doc = Document::new(text);
        let analyzer = Analyzer::builder().add(UntypedWordTokenizer::default()).add(step).build().unwrap();
        analyzer.run(std::slice::from_mut(&mut doc)).remove(0).unwrap();
        doc
    };
    let doc = run(CountryAnnotator::new());
    assert_eq!(rows(&doc), [row("Australian", "nationality", 0.63), row("Japan", "location", 0.95)]);
    let (entities, tokens) = (doc.get::<Entities>().unwrap(), doc.get::<Tokens>().unwrap());
    for (i, span) in entities.spans.iter() {
        let words = entities.tokens[i.get()];
        assert_eq!((words.len(), tokens.spans.get(words.start)), (1, span));
    }
    // The readers that take an entity for sure know its scores.
    assert_eq!(least_entity_score(&doc, Key::<Entities>::DEFAULT.id()), PLACE_SCORE);
    let all = run(CountryAnnotator::new().with_min_score(0.0).unwrap());
    assert_eq!(rows(&all)[0], row("England", "location", 0.62));
    assert_eq!(rows(&all)[1..], rows(&doc));
}

#[test]
fn the_other_steps_entities_stay_and_hide_a_part_of_them() {
    let kinds = TagSet::new("other", &["person", "Location", "organization"]);
    let text = "From Mexico City, Anna of Norway and Bob Singapore saw Peru and Reserve Bank Kenya, a Kenyan firm.";
    let given =
        [("Mexico City", 1, 0.9), ("Anna of Norway", 0, 0.5), ("Bob", 0, 0.0), ("Peru and Reserve Bank Kenya", 2, 0.0)];
    let doc = after(CountryAnnotator::new().with_min_score(0.0).unwrap(), text, kinds, &given);
    assert_eq!(
        rows(&doc),
        [
            row("Mexico City", "Location", 0.9),
            row("Anna of Norway", "person", 0.5),
            row("Bob", "person", 0.0),
            row("Singapore", "Location", 0.10),
            row("Peru and Reserve Bank Kenya", "organization", 0.0),
            row("Kenyan", "nationality", 0.63),
        ]
    );
}

#[test]
fn one_place_of_both_steps_is_one_entity_with_the_better_score() {
    let kinds = TagSet::new("other", &["location", "person", "nationality"]);
    let text = "Singapore, Jordan, Peru, Norway, Kenya, a Danish ship";
    let given = [
        ("Singapore", 0, 0.8),
        ("Peru", 0, 0.99),
        // A step without scores keeps them.
        ("Norway", 0, 0.0),
        // The scores of a model say nothing of a doubt.
        ("Kenya", 1, 0.3),
        ("Danish", 2, 0.4),
    ];
    let doc = after(CountryAnnotator::new(), text, kinds, &given);
    assert_eq!(
        rows(&doc),
        [
            row("Singapore", "location", 0.95),
            row("Jordan", "location", 0.95),
            row("Peru", "location", 0.99),
            row("Norway", "location", 0.0),
            row("Kenya", "person", 0.3),
            row("Danish", "nationality", 0.63),
        ]
    );
}

#[test]
fn a_name_the_place_step_doubts_hides_nothing() {
    let kinds = TagSet::new(PLACE_NAMES, &["location", "person"]);
    let given = [("Anna of Norway", 1, 0.57), ("Port of Peru", 0, 0.9)];
    let doc = after(CountryAnnotator::new(), "Anna of Norway saw the Port of Peru.", kinds, &given);
    let want =
        [row("Anna of Norway", "person", 0.57), row("Norway", "location", 0.95), row("Port of Peru", "location", 0.9)];
    assert_eq!(rows(&doc), want);
}

/// The names of `doc` that a reader takes for sure, and the least score.
fn sure(doc: &Document) -> (f64, Vec<String>) {
    let (entities, least) = (doc.get::<Entities>().unwrap(), least_entity_score(doc, Key::<Entities>::DEFAULT.id()));
    // A reader of the result alone leaves out the same names.
    let annotator = doc.provenance(Key::<Entities>::DEFAULT.id()).unwrap().annotator;
    for (i, &score) in entities.score.iter().enumerate() {
        let label = entities.kinds.label(entities.kind[i]);
        let of_type = least_type_score(annotator, &entities.kinds.name, label);
        assert_eq!(score > 0.0 && score < of_type, entities.is_below(i, least), "{label} {score}");
    }
    let rows = rows(doc).into_iter().enumerate().filter(|(i, _)| !entities.is_below(*i, least));
    (least, rows.map(|(_, row)| row.0).collect())
}

#[test]
fn the_least_score_is_for_the_places_of_the_two_steps() {
    let text = "Anna Moss of the Boston Desk took a Danish ship to the Gulf of Oman and Peru.";
    let given = [("Anna Moss", 1, 0.6), ("Boston Desk", 2, 0.6)];
    let labels = ["location", "person", "organization"];
    let run = |name: &str, step: CountryAnnotator| after(step, text, TagSet::new(name, &labels), &given);
    let every = || CountryAnnotator::new().with_min_score(0.0).unwrap();
    // The scores of a model have another meaning, and the step adds sure
    // names to them.
    let all = ["Anna Moss", "Boston Desk", "Danish", "Peru"].map(str::to_string).to_vec();
    let doc = run("model", CountryAnnotator::new());
    assert_eq!((sure(&doc), rows(&doc).len()), ((0.0, all.clone()), 4));
    assert_eq!(doc.get::<Entities>().unwrap().kinds.name, "model");
    // With the names it doubts beside them, the bound is for the places.
    let doc = run("model", every());
    assert_eq!((sure(&doc), rows(&doc).len()), ((PLACE_SCORE, all.clone()), 5));
    assert_eq!(doc.get::<Entities>().unwrap().kinds.name, COUNTRY_NAMES);
    // The place-name step doubts its persons and organisations as well.
    let doc = run(PLACE_NAMES, every());
    assert_eq!((sure(&doc), rows(&doc).len()), ((PLACE_SCORE, all[2..].to_vec()), 5));
}

#[test]
fn entities_out_of_order_and_nested_are_put_in_order() {
    let kinds = TagSet::new("other", &["organization", "location"]);
    let text = "The Port Authority of Oslo and Norway met Sweden in Oslo Fjord.";
    let given = [("Oslo Fjord", 1, 0.9), ("Port Authority of Oslo and Norway", 0, 0.9), ("Port", 1, 0.9)];
    let doc = after(CountryAnnotator::new(), text, kinds, &given);
    let names = |doc: &Document| -> Vec<String> { rows(doc).into_iter().map(|r| r.0).collect() };
    assert_eq!(names(&doc), ["Port", "Port Authority of Oslo and Norway", "Sweden", "Oslo Fjord"]);
    // The longer one goes on behind the one inside it.
    let kinds = TagSet::new("other", &["organization", "location"]);
    let given = [("Friends of Oslo and Norway", 0, 0.9), ("Oslo", 1, 0.9)];
    let doc = after(CountryAnnotator::new(), "The Friends of Oslo and Norway met.", kinds, &given);
    assert_eq!(names(&doc), ["Friends of Oslo and Norway", "Oslo"]);
}

#[test]
fn a_nationality_word_in_a_name_and_a_country_beside_one_are_written() {
    let kinds = TagSet::new("other", &["organization"]);
    let text = "The Council of Australian Cities flew Oslo-Norway.";
    let given = [("Council of Australian Cities", 0, 0.9), ("Oslo-", 0, 0.9)];
    let doc = after(CountryAnnotator::new(), text, kinds, &given);
    let names: Vec<String> = rows(&doc).into_iter().map(|r| r.0).collect();
    assert_eq!(names, ["Council of Australian Cities", "Australian", "Oslo-", "Norway"]);
}

/// The tokenizer keeps `Australia's` in one token, so no token is inside the
/// name.
#[test]
fn a_name_before_an_apostrophe_has_the_token_it_is_in() {
    let text = "Australia's coal, New Zealand's wool and Norway.";
    let doc = after(CountryAnnotator::new(), text, TagSet::new("other", &["location"]), &[]);
    let (entities, tokens) = (doc.get::<Entities>().unwrap(), doc.get::<Tokens>().unwrap());
    let words = |i: usize| -> Vec<&str> {
        let range = entities.tokens[i];
        range.iter().map(|ix| &text[tokens.spans.get(ix).range()]).collect()
    };
    let words: Vec<Vec<&str>> = (0..entities.tokens.len()).map(words).collect();
    assert_eq!(words, [vec!["Australia's"], vec!["New", "Zealand's"], vec!["Norway"]]);
}

#[test]
fn the_labels_of_the_other_step_keep_their_concepts() {
    let concept = TagConcept::new(Some("http://example.org/Person"), None::<&str>);
    let kinds = TagSet::try_with_concepts("other", &["person"], vec![concept]).unwrap();
    let doc = after(CountryAnnotator::new(), "Anna saw Norway.", kinds, &[("Anna", 0, 0.9)]);
    let entities = doc.get::<Entities>().unwrap();
    assert_eq!(entities.kinds.labels(), [Box::from("person"), Box::from("location"), Box::from("nationality")]);
    assert_eq!(entities.kinds.iri(Tag(0)), Some("http://example.org/Person"));
    assert_eq!(entities.kinds.iri(Tag(1)), None);
    assert_eq!(entities.kinds.name, "other");
}

#[test]
fn the_least_score_is_in_the_hash() {
    let hash = |step: CountryAnnotator| step.config_hash();
    assert_eq!(hash(CountryAnnotator::new()), hash(CountryAnnotator::default().with_min_score(PLACE_SCORE).unwrap()));
    assert_ne!(hash(CountryAnnotator::new()), hash(CountryAnnotator::new().with_min_score(0.0).unwrap()));
}

#[test]
fn two_writers_of_one_layer_are_refused() {
    let build = |second: Bound<CountryAnnotator>| {
        let first = Bound::new(CountryAnnotator::new());
        Analyzer::builder().add(UntypedWordTokenizer::default()).step(first).step(second).build()
    };
    assert!(build(Bound::new(CountryAnnotator::new())).is_err());
}
