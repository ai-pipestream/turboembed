//! Each reading of a model's answer in the `models` example, on small
//! answers built here, and the two looks at the real models' answers
//! that the lesson's text needs past what the program prints.

use turbo_client::proto::ModelInferResponse;
use turbo_client::proto::model_infer_response::InferOutputTensor;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    DependencyAnnotation, DocumentGraphResponse, EntityAnnotation, LayerWireStatus, LemmaAnnotation, PosTagAnnotation,
    SentenceAnnotation, SpanFragment, TimeAnnotation, TokenAnnotation, TypedAnnotation, TypedDocumentResult,
    TypedLayer,
};

use crate::models::models;

fn annotation(start: usize, end: usize, value: Value) -> TypedAnnotation {
    TypedAnnotation {
        spans: vec![SpanFragment { start: start as u32, end: end as u32, ..Default::default() }],
        value: Some(value),
        ..Default::default()
    }
}

fn layer(id: &str, instance: &str, annotations: Vec<TypedAnnotation>) -> TypedLayer {
    let status = LayerWireStatus::Ok as i32;
    TypedLayer { id: id.into(), instance: instance.into(), status, annotations, ..Default::default() }
}

/// Where each word of `text`, split at spaces, starts and ends.
fn spans(text: &str) -> Vec<(usize, usize)> {
    text.split(' ').map(|w| (w.as_ptr() as usize - text.as_ptr() as usize, w.len())).map(|(s, n)| (s, s + n)).collect()
}

/// An answer for `text`, whose words are its parts between spaces, with
/// a first sentence of its first `first` words, and `more` layers.
fn answer(text: &str, first: usize, more: Vec<TypedLayer>) -> DocumentGraphResponse {
    let words = spans(text);
    let tokens = words.iter().map(|&(s, e)| annotation(s, e, Value::Token(TokenAnnotation::default()))).collect();
    let sentence = |s, e| annotation(s, e, Value::Sentence(SentenceAnnotation::default()));
    let mut sentences = vec![sentence(0, words[first - 1].1)];
    if first < words.len() {
        sentences.push(sentence(words[first].0, text.len()));
    }
    let mut layers = vec![layer("turbo:sentences", "", sentences), layer("turbo:tokens", "", tokens)];
    layers.extend(more);
    let typed = TypedDocumentResult { layers, ..Default::default() };
    DocumentGraphResponse { source_text: text.into(), typed: Some(typed), ..Default::default() }
}

/// A layer with one annotation a word.
fn per_word(text: &str, id: &str, values: Vec<Value>) -> TypedLayer {
    layer(id, "", spans(text).into_iter().zip(values).map(|((s, e), v)| annotation(s, e, v)).collect())
}

/// The vectors as `ModelInfer` answers them, in raw bytes.
fn vectors(width: usize, numbers: &[f32]) -> ModelInferResponse {
    let output = InferOutputTensor {
        name: "vectors".into(),
        datatype: "FP32".into(),
        shape: vec![(numbers.len() / width) as i64, width as i64],
        ..Default::default()
    };
    let raw: Vec<u8> = numbers.iter().flat_map(|x| x.to_le_bytes()).collect();
    ModelInferResponse { outputs: vec![output], raw_output_contents: vec![raw.into()], ..Default::default() }
}

#[test]
fn the_closest_sentence_is_named_and_a_tie_names_both() {
    // The question along the first axis; sentences across it, along it
    // and at 45 degrees.
    let answer = vectors(2, &[2.0, 0.0, 0.0, 1.0, 5.0, 0.0, 1.0, 1.0]);
    assert_eq!(
        models::closest("m", "Q?", &answer, 3).unwrap(),
        "m: \"Q?\" is closest to sentence 2.\n\nsentence  cosine similarity\n\
         1                     0.000\n2                     1.000\n3                     0.707\n"
    );
    // Scores that print the same are a tie: 1 and 0.9999998 here.
    let tie = vectors(2, &[1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 7.0, 0.004]);
    let said = models::closest("m", "Q?", &tie, 3).unwrap();
    assert!(said.starts_with("m: \"Q?\" is closest to sentences 1 and 3.\n"), "{said}");
    // A question of no word the model knows is close to nothing.
    let zero = vectors(2, &[0.0, 0.0, 3.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        models::closest("m", "Q?", &zero, 2).unwrap(),
        "m: The model found no word that it knows in the question, so every score is 0.\n\n\
         sentence  cosine similarity\n1                     0.000\n2                     0.000\n"
    );
    // A vector of zeros scores 0, not nothing; a hair under zero is no -0.000.
    assert!(said.contains("2                     0.000\n"), "{said}");
    let under = vectors(2, &[1.0, 0.0, -1e-9, 1.0]);
    assert!(models::closest("m", "Q?", &under, 1).unwrap().contains("  0.000\n"));
    let short = models::closest("m", "Q?", &vectors(2, &[1.0, 0.0]), 1).unwrap_err();
    assert_eq!(short, "the answer does not hold one vector for each of 2 texts");
    let mut ragged = vectors(2, &[1.0, 0.0, 1.0, 0.0]);
    ragged.raw_output_contents = vec![vec![0; 17].into()];
    assert_eq!(models::closest("m", "Q?", &ragged, 1).unwrap_err(), "the answer's numbers end in the middle of one");
}

#[test]
fn tags_follow_the_first_sentences_words() {
    let text = "Cats sleep . Dogs";
    let tag = |i, t: &str| Value::PosTag(PosTagAnnotation { target_index: i, tag: t.into(), ..Default::default() });
    let pos = per_word(text, "turbo:pos", vec![tag(0, "NNS"), tag(1, "VBP"), tag(2, "."), tag(3, "NNS")]);
    assert_eq!(
        models::tagged("m", &answer(text, 3, vec![pos])).unwrap(),
        "m: the first sentence, with the model's tag after each word.\n\nCats NNS, sleep VBP, . .\n"
    );
    assert_eq!(models::tagged("m", &answer(text, 3, vec![])).unwrap_err(), "the answer has no layer turbo:pos");
    let mut failed = per_word(text, "turbo:pos", vec![tag(0, "NNS")]);
    failed.status = LayerWireStatus::Failed as i32;
    assert_eq!(
        models::tagged("m", &answer(text, 3, vec![failed])).unwrap_err(),
        "the server did not finish the layer turbo:pos"
    );
}

#[test]
fn a_lemma_differs_by_more_than_a_capital() {
    let text = "He left THE houses";
    let lemma = |i, l: &str| Value::Lemma(LemmaAnnotation { target_index: i, lemma: l.into() });
    let of = |values| answer(text, 4, vec![per_word(text, "turbo:lemmas", values)]);
    let out = of(vec![lemma(0, "he"), lemma(1, "leave"), lemma(2, "the"), lemma(3, "house")]);
    assert_eq!(
        models::lemmas("m", &out).unwrap(),
        "m: 2 of 4 words are not in their dictionary form.\n\nword    lemma\nleft    leave\nhouses  house\n"
    );
    let one = of(vec![lemma(0, "he"), lemma(1, "leave"), lemma(2, "the"), lemma(3, "houses")]);
    assert!(models::lemmas("m", &one).unwrap().starts_with("m: 1 of 4 words is not in its dictionary form.\n"));
    let none = of(vec![lemma(0, "he"), lemma(1, "left"), lemma(2, "The"), lemma(3, "houses")]);
    assert_eq!(models::lemmas("m", &none).unwrap(), "m: all 4 words are in their dictionary form.\n");
}

/// `saw` over `I` and `dog`, `the` and `big` under `dog`: heads given as
/// `None` for a root, in the order of the words.
fn tree_of(heads: &[Option<u32>]) -> String {
    let text = "I saw the big dog . Then";
    let labels = ["nsubj", "root", "det", "amod", "obj", "punct", "advmod"];
    let values = heads.iter().zip(labels).enumerate().map(|(i, (head, label))| {
        Value::Dependency(DependencyAnnotation {
            target_index: i as u32,
            head_index: *head,
            relation: label.into(),
            ..Default::default()
        })
    });
    let layer = per_word(text, "turbo:dependencies", values.collect());
    models::tree("m", &answer(text, 6, vec![layer])).unwrap()
}

#[test]
fn a_tree_is_drawn_and_what_is_no_tree_is_a_table() {
    let heading = "m: the first sentence as a tree, each word under the word it depends on.\n\n";
    let drawn = tree_of(&[Some(1), None, Some(4), Some(4), Some(1), Some(1), None]);
    let want = "saw        root\n├─ I       nsubj\n├─ dog     obj\n│  ├─ the  det\n│  └─ big  amod\n└─ .       punct\n";
    assert_eq!(drawn, format!("{heading}{want}"));

    let no_root = [Some(1), Some(0), Some(4), Some(4), Some(1), Some(1), None];
    let two_roots = [Some(1), None, Some(4), Some(4), None, Some(1), None];
    // One root, and two words that lead only to each other.
    let circle = [Some(1), None, Some(3), Some(2), Some(1), Some(1), None];
    // A head in the next sentence.
    let outside = [Some(6), None, Some(4), Some(4), Some(1), Some(1), None];
    // A word the model said nothing about.
    let silent = [Some(1), None, Some(4), Some(4), Some(1)];
    for heads in [&no_root[..], &two_roots, &circle, &outside, &silent] {
        let said = tree_of(heads);
        let start = format!("{heading}{}\n\nword  head", models::NOT_A_TREE);
        assert!(said.starts_with(&start), "{heads:?}: {said}");
        assert_eq!(said.lines().count(), 5 + 6, "{said}");
    }
    let said = tree_of(&circle);
    assert!(said.contains("\nI     saw   nsubj\nsaw   -     root\nthe   big   det\nbig   the   amod\n"), "{said}");
}

#[test]
fn a_mention_is_taken_once_and_only_a_date_is_a_date() {
    let text = "Paris 1900 tomorrow hourly in May";
    let entity = |tagset: &str, kind: &str| {
        Value::Entity(EntityAnnotation { tagset: tagset.into(), kind: kind.into(), ..Default::default() })
    };
    let time = |kind: &str, timex: &str| {
        Value::Time(TimeAnnotation { kind: kind.into(), timex: timex.into(), ..Default::default() })
    };
    let places = vec![annotation(0, 5, entity("turbo-geo:names", "location"))];
    let layers = vec![
        layer("turbo:entities", "places", places.clone()),
        layer("turbo:entities", "again", places),
        // Another tagset's location is not the list of cities'.
        layer("turbo:entities", "", vec![annotation(6, 10, entity("ner", "location"))]),
        layer(
            "turbo:times",
            "",
            vec![
                annotation(6, 10, time("date", "1900")),
                annotation(11, 19, time("date", "")),
                annotation(20, 26, time("set", "P1H")),
                annotation(30, 33, time("daterange", "XXXX-05")),
            ],
        ),
    ];
    assert_eq!(
        models::found_rows(&answer(text, 6, layers)).unwrap(),
        "sentences  1\nplaces     Paris\n\
         dates      1900 (1900), tomorrow (no day of the calendar), May (XXXX-05)\n\
         money      none in this sample\n"
    );
    assert_eq!(models::grouped("20000"), "20,000");
    assert_eq!(models::grouped("-1234567.50"), "-1,234,567.50");
    assert_eq!(models::grouped("-100"), "-100");
}

#[test]
fn a_name_with_a_low_score_is_no_place_and_one_without_a_score_is() {
    let text = "Alice Mary Paris Rome";
    let places = |scores: [Option<f64>; 4]| {
        let city = EntityAnnotation { tagset: "turbo-geo:names".into(), kind: "location".into(), ..Default::default() };
        let mut names = per_word(text, "turbo:entities", vec![Value::Entity(city); 4]);
        for (name, score) in names.annotations.iter_mut().zip(scores) {
            name.probability = score;
        }
        let rows = models::found_rows(&answer(text, 4, vec![names])).unwrap();
        rows.lines().nth(1).unwrap().strip_prefix("places     ").unwrap().to_owned()
    };
    assert_eq!(places([Some(0.15), Some(0.79), Some(0.8), None]), "Paris, Rome");
    assert_eq!(places([Some(0.15); 4]), "none in this sample");
}

/// The right Penn Treebank tag of each word of the lesson's sample,
/// decided by hand, one sentence a line.
const RIGHT_TAGS: &str = "NNP NNP VBD NNP IN CD NNP CD IN PRP$ NN NNP \
                          PRP VBD VBN CD IN PRP MD VB RB IN CD NNS \
                          IN NNP PRP VBD DT NN IN NNP CC NNP DT NN VBD RB VBG IN DT NN";

/// How many of the sample's words the real model tags right, how many
/// words there are, and the words it tags wrong with the tags it gives.
pub async fn tags_against_the_right_ones(server: &str, text: &str, name: &str) -> (usize, usize, Vec<String>) {
    let steps = [models::BUILT_IN[0], models::BUILT_IN[1], models::BUILT_IN[2], "turbo-tagger:pos"];
    let answer = models::analyzed(server, models::request_of(text, name, &steps)).await.unwrap();
    let layers = &answer.typed.as_ref().unwrap().layers;
    let pos = &layers.iter().find(|l| l.id == "turbo:pos").unwrap().annotations;
    let right: Vec<&str> = RIGHT_TAGS.split_whitespace().collect();
    assert_eq!(pos.len(), right.len(), "one tag a word");
    let mut wrong = vec![];
    for (a, want) in pos.iter().zip(&right) {
        let Some(Value::PosTag(tag)) = &a.value else { panic!("not a tag") };
        if tag.tag != *want {
            wrong.push(format!("{} {}", &text[a.spans[0].start as usize..a.spans[0].end as usize], tag.tag));
        }
    }
    (right.len() - wrong.len(), right.len(), wrong)
}

/// The steps that need no model find nothing in the sample's words for
/// people: no annotation of an entity touches one.
pub async fn no_person_is_found(server: &str, text: &str) {
    let answer = models::analyzed(server, models::request_of(text, "", &models::BUILT_IN)).await.unwrap();
    let layers = &answer.typed.as_ref().unwrap().layers;
    let entities: Vec<_> = layers.iter().filter(|l| l.id == "turbo:entities").flat_map(|l| &l.annotations).collect();
    assert!(!entities.is_empty(), "the steps found entities");
    for person in ["Phileas Fogg", "Passepartout", "Fix"] {
        let start = text.find(person).unwrap() as u32;
        let end = start + person.len() as u32;
        let on = entities.iter().find(|a| a.spans.iter().any(|s| s.start < end && start < s.end));
        assert!(on.is_none(), "{person} is found: {on:?}");
    }
}

/// The real model's lemmas of `He` and `In` differ by the capital alone.
pub async fn capitals(server: &str, text: &str, name: &str) {
    let steps = [models::BUILT_IN[0], models::BUILT_IN[1], models::BUILT_IN[2], "turbo-tagger:lemmas"];
    let answer = models::analyzed(server, models::request_of(text, name, &steps)).await.unwrap();
    let layers = &answer.typed.as_ref().unwrap().layers;
    let lemmas = &layers.iter().find(|l| l.id == "turbo:lemmas").unwrap().annotations;
    for (word, want) in [("He", "he"), ("In", "in")] {
        let start = text.find(&format!("{word} ")).unwrap() as u32;
        let found = lemmas.iter().find(|a| a.spans[0].start == start).unwrap();
        let Some(Value::Lemma(lemma)) = &found.value else { panic!("not a lemma") };
        assert_eq!(lemma.lemma, want, "{word}");
    }
}
