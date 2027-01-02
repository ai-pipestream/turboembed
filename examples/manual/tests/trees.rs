//! The `parse` and `triples` examples, run against a real server in this
//! process with the small test model that has a parser: which model the
//! programs pick, what they print for the answer, and the rows of the
//! second one for the trees that the lesson's model gives. That model is
//! 574.0 MiB and has a licence a user has to agree to, which no test does
//! for them. So the lesson's printouts, and what it says of sentences, are
//! held on a server that has the model, when `TURBO_MANUAL_MODELS_SERVER`
//! names one. What it says of the model itself is in the catalog, and in
//! the model's manifest where that is.

use std::path::{Path, PathBuf};

use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    DependencyAnnotation, SpanFragment, TypedAnnotation, TypedDocumentResult, TypedLayer,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::trees::{self, Trees, Word};
use turbo_manual_examples::{Settings, causes};

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/cosine.rs"]
mod cosine;
#[allow(dead_code)]
#[path = "../../../manual/examples/parse.rs"]
mod parse;
#[allow(dead_code)]
#[path = "../../../manual/examples/triples.rs"]
mod triples;

const LESSON_MODEL: &str = "turbo-en-ewt-deps-modernbert-base-lora16-1";

/// Sentences of the lesson with the trees its model gives them: for each
/// word its head, counted from 1 with 0 for the root, and its relation.
const DETECTIVE: (&str, &str) = (
    "The detective who followed Fogg arrested him in Liverpool.",
    "2/det 6/nsubj 4/nsubj 2/acl:relcl 4/obj 0/root 6/obj 9/case 6/obl",
);
const CAUGHT: (&str, &str) = ("The police caught the robber.", "2/det 3/nsubj 0/root 5/det 3/obj");
const WAS_CAUGHT: (&str, &str) =
    ("The robber was caught by the police.", "2/det 4/nsubj:pass 4/aux:pass 0/root 7/case 7/det 4/obl:agent");
const STORY: [(&str, &str); 6] = [
    (
        "Phileas Fogg bet half his fortune on a trip around the world.",
        "3/nsubj 1/flat 0/root 6/det:predet 6/nmod:poss 3/obj 9/case 9/det 3/obl 12/case 12/det 9/nmod",
    ),
    (
        "A detective took him for a bank robber and followed him.",
        "2/det 3/nsubj 0/root 3/obj 8/case 8/det 8/compound 3/obl 10/cc 3/conj 10/obj",
    ),
    ("In India, Passepartout rescued a young widow, Aouda.", "2/case 4/obl 4/nsubj 0/root 7/det 7/amod 4/obj 7/appos"),
    ("The detective arrested Fogg in Liverpool.", "2/det 3/nsubj 0/root 3/obj 6/case 3/obl"),
    (
        "The real robber had been caught by the police in Edinburgh.",
        "3/det 3/amod 6/nsubj:pass 6/aux 6/aux:pass 0/root 9/case 9/det 6/obl:agent 11/case 6/obl",
    ),
    ("Aouda married Fogg.", "2/nsubj 0/root 2/obj"),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A real bundle under the folder the browser runs name
/// (`TURBO_E2E_LESSON_BUNDLES`), else under `.lessons/bundles` of this
/// checkout. None when neither holds it.
fn real_bundle(name: &str) -> Option<PathBuf> {
    let folder =
        std::env::var_os("TURBO_E2E_LESSON_BUNDLES").map_or_else(|| root().join(".lessons/bundles"), PathBuf::from);
    let bundle = folder.join(name);
    if bundle.join("manifest.json").is_file() {
        return Some(turbo_pins::require(bundle));
    }
    eprintln!("skipped: no {name} bundle in {}; set TURBO_E2E_LESSON_BUNDLES", folder.display());
    None
}

/// A server with each bundle loaded under its name, and its address.
async fn serving(models: &[(&str, PathBuf)]) -> (Server, String) {
    let model = |(name, bundle): &(&str, PathBuf)| {
        ModelConfig::parse(&format!("name={name},bundle={},device=cpu,sessions=1", bundle.display())).unwrap()
    };
    let listen = "127.0.0.1:0".parse().unwrap();
    let models = models.iter().map(model).collect();
    let server = Server::start(listen, models, DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

/// A test bundle of the repository.
fn testdata(name: &str) -> PathBuf {
    root().join("testdata").join(name)
}

fn lesson() -> String {
    std::fs::read_to_string(root().join("manual/syntax/dependency-parsing.md")).unwrap()
}

/// The lesson says `sentence`, whatever its line breaks.
fn says(sentence: &str) -> String {
    let flat = lesson().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
    format!("the lesson says: {sentence}")
}

/// The first `text` printout after `mark` in the lesson.
fn printout_after(mark: &str) -> String {
    let page = lesson();
    let after = page.split_once(mark).unwrap_or_else(|| panic!("the lesson has {mark}")).1;
    after.split_once("```text\n").unwrap().1.split_once("```").unwrap().0.to_owned()
}

/// A text of these sentences with their trees, as `trees::read` gives them.
fn written(sentences: &[(&str, &str)]) -> Trees {
    let mut out = Trees::default();
    for (sentence, arcs) in sentences {
        let (at, first) = (out.text.len(), out.words.len());
        let mut from = 0;
        for arc in arcs.split(' ') {
            let start = from + sentence[from..].find(char::is_alphanumeric).unwrap();
            let end = start + sentence[start..].find(|c: char| !c.is_alphanumeric()).unwrap();
            let (head, relation) = arc.split_once('/').unwrap();
            let head = head.parse::<usize>().unwrap().checked_sub(1).map(|head| first + head);
            out.words.push(Word { place: at + start..at + end, head, relation: relation.into() });
            from = end;
        }
        assert!(!sentence[from..].contains(char::is_alphanumeric), "{sentence} has an arc for each word");
        out.sentences.push(first..out.words.len());
        out.text.push_str(sentence);
        out.text.push(' ');
    }
    out.text.pop();
    out
}

/// The rows of a text, each in one line.
fn rows(sentences: &[(&str, &str)]) -> Vec<String> {
    let line = |row: triples::Row| format!("{} / {} / {} ({})", row.who, row.verb, row.what, row.pattern);
    triples::rows(&written(sentences)).unwrap().into_iter().map(line).collect()
}

/// The program runs on the model it is given and prints a row for every
/// word, and the head and relation in it are the server's own.
#[tokio::test]
async fn parse_prints_a_row_for_each_word_from_the_model_it_is_given() {
    let models = [("embeds", testdata("tiny-bert-bundle")), ("parses", testdata("tiny-bert-heads-bundle"))];
    let (server, at) = serving(&models).await;
    let text = "Fogg’s ship left. Aouda, too, was on it!";
    let of = |more: &[(&str, &str)]| Settings::of(&[&[("server", at.as_str()), ("text", text)], more].concat());
    let out = parse::run(&of(&[("model", "parses")])).await.unwrap();
    let trees = trees::trees_of(&of(&[("model", "parses")])).await.unwrap();
    assert_eq!(parse::printed(&trees), out);
    let words: Vec<&str> = (0..trees.words.len()).map(|i| trees.written(i)).collect();
    assert_eq!(words, ["Fogg’s", "ship", "left", "Aouda", "too", "was", "on", "it"], "no comma is a word");
    assert_eq!(trees.sentences, [0..3, 3..8]);
    for its in &trees.sentences {
        let heads: Vec<Option<usize>> = its.clone().map(|i| trees.words[i].head).collect();
        assert_eq!(heads.iter().filter(|head| head.is_none()).count(), 1, "one root in {its:?}: {heads:?}");
        assert!(heads.iter().flatten().all(|head| its.contains(head)), "no head in another sentence: {heads:?}");
    }
    let shown: Vec<&str> = out.lines().filter(|l| l.starts_with(|c: char| c.is_ascii_digit())).collect();
    assert_eq!(shown.len(), 8, "{out}");
    for (line, word) in shown.iter().zip(&words) {
        assert_eq!(line.split_whitespace().nth(1), Some(*word), "{out}");
    }
    // The model named is the one that is asked.
    assert_eq!(parse::run(&of(&[("model", "parses")])).await.unwrap(), out);
    let why = parse::run(&of(&[("model", "nobody")])).await.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    // A text without a word has no tree to print, and no row.
    let none = Settings::of(&[("server", at.as_str()), ("model", "parses"), ("text", "?!")]);
    assert_eq!(parse::run(&none).await.unwrap_err().to_string(), "the text has no word in it");
    assert_eq!(triples::run(&none).await.unwrap(), "None of the three patterns matched.\n");
    server.stop().await;
}

#[tokio::test]
async fn a_command_that_cannot_run_says_why() {
    let (server, at) = serving(&[("embeds", testdata("tiny-bert-bundle"))]).await;
    let of = |pairs: &[(&str, &str)]| Settings::of(&[&[("server", at.as_str())], pairs].concat());
    for (pairs, why) in [
        (vec![("text", "a")], format!("the server at {at} serves no model for --model: load one")),
        (vec![], "the block has no text: give one or more --text 'line'".to_owned()),
        (
            vec![("text", "a"), ("language", "en")],
            "--language is not a setting of this block: it takes --model, --text, --server".to_owned(),
        ),
    ] {
        assert_eq!(parse::run(&of(&pairs)).await.unwrap_err().to_string(), why);
        assert_eq!(triples::run(&of(&pairs)).await.unwrap_err().to_string(), why);
    }
    server.stop().await;
    // With no server there, the failure says so and nothing hangs.
    for why in [parse::run(&of(&[("text", "a")])).await, triples::run(&of(&[("text", "a")])).await] {
        let why = causes(why.unwrap_err().as_ref());
        assert!(why.contains("tcp connect error"), "{why}");
    }
}

/// An answer about `text`: places in bytes, and for each arc the word,
/// its head and the relation.
fn answer(
    text: &str,
    sentences: &[(u32, u32)],
    words: &[(u32, u32)],
    arcs: &[(u32, Option<u32>, &str)],
) -> TypedDocumentResult {
    let at = |&(start, end): &(u32, u32), value| TypedAnnotation {
        spans: vec![SpanFragment { start, end, ..Default::default() }],
        value,
        ..Default::default()
    };
    let arc = |&(target_index, head_index, relation): &(u32, Option<u32>, &str)| {
        let value = DependencyAnnotation { target_index, head_index, relation: relation.into(), ..Default::default() };
        at(&words[target_index as usize % words.len()], Some(Value::Dependency(value)))
    };
    let layer = |id: &str, annotations| TypedLayer { id: id.into(), annotations, ..Default::default() };
    TypedDocumentResult {
        raw_text: text.into(),
        layers: vec![
            layer("turbo:sentences", sentences.iter().map(|s| at(s, None)).collect()),
            layer("turbo:tokens", words.iter().map(|w| at(w, None)).collect()),
            layer("turbo:dependencies", arcs.iter().map(arc).collect()),
        ],
        ..Default::default()
    }
}

#[test]
fn an_answer_is_read_by_the_numbers_of_its_words() {
    // The é is two bytes long, and the last "sentence" has no word.
    let text = "Verne né. Oui. ...";
    let (sentences, words) = ([(0, 10), (11, 15), (16, 19)], [(0, 5), (6, 9), (11, 14)]);
    let arcs = [(2, None, "root"), (0, Some(1), "nsubj"), (1, None, "root")];
    let trees = trees::read(&answer(text, &sentences, &words, &arcs)).unwrap();
    assert_eq!(trees.sentences, [0..2, 2..3]);
    assert_eq!((0..3).map(|i| trees.written(i)).collect::<Vec<_>>(), ["Verne", "né", "Oui"]);
    assert_eq!(trees.words[0], Word { place: 0..5, head: Some(1), relation: "nsubj".into() });
    assert_eq!(trees.up(0).collect::<Vec<_>>(), [0, 1]);

    let why = |arcs: &[_]| trees::read(&answer(text, &sentences, &words, arcs)).unwrap_err();
    assert_eq!(why(&arcs[..2]), "the answer has a word without a relation");
    for (word, head) in [(3, None), (0, Some(3))] {
        let arc = (word, head, "obj");
        assert_eq!(why(&[&arcs[..], &[arc]].concat()), "an arc joins words that the text does not have");
    }
    for id in ["turbo:sentences", "turbo:tokens", "turbo:dependencies"] {
        let mut some = answer(text, &sentences, &words, &arcs);
        some.layers.retain(|layer| layer.id != id);
        assert_eq!(trees::read(&some).unwrap_err(), format!("the answer has no {id} layer"));
    }
    // A place that is not one of the text is refused, not a panic.
    let half = answer(text, &sentences, &[(0, 8), (6, 9), (11, 14)], &arcs);
    assert_eq!(trees::read(&half).unwrap_err(), "an annotation is not in the text");
}

#[test]
fn a_phrase_is_a_word_with_all_that_is_under_it() {
    let detective = written(&[DETECTIVE]);
    assert_eq!(detective.phrase(1), "The detective who followed Fogg");
    assert_eq!(detective.phrase(8), "Liverpool", "without the preposition it opens with");
    // A line break in a phrase is a space, and a word that is not in it leaves three dots.
    let mut broken = written(&[("a b c.", "0/root 3/x 1/x")]);
    broken.text = "a\nb c.".into();
    assert_eq!(broken.phrase(0), "a b c");
    broken.words[2].head = Some(0);
    broken.words[1].head = None;
    assert_eq!(broken.phrase(0), "a … c");
    // The 's of an owner comes after its word, and stays.
    assert_eq!(written(&[("Fogg 's ship left.", "3/nmod:poss 1/case 4/nsubj 0/root")]).phrase(0), "Fogg 's");
}

#[test]
fn each_sentence_has_a_table_of_its_own() {
    let trees = written(&[("Aouda smiled.", "2/nsubj 0/root"), CAUGHT]);
    let want = "#  word     head        relation\n\
                1    Aouda  smiled (2)  nsubj\n\
                2  smiled   none        root\n\
                subject of smiled: Aouda\n\n\
                #  word      head        relation\n\
                1      The   police (2)  det\n\
                2    police  caught (3)  nsubj\n\
                3  caught    none        root\n\
                4      the   robber (5)  det\n\
                5    robber  caught (3)  obj\n\
                subject of caught: The police\n\
                object of caught: the robber\n";
    assert_eq!(parse::printed(&trees), want);
    assert_eq!(parse::printed(&written(&[DETECTIVE])), printout_after("[parse program](../examples/parse.rs)"));
    let passive = parse::printed(&written(&[WAS_CAUGHT]));
    assert!(passive.ends_with("passive subject of caught: The robber\nagent of caught: the police\n"), "{passive}");
}

/// The rows of the lesson's story are those the page's figure has for
/// the same trees (`demo/web/test/viztriplestory.test.ts`).
#[test]
fn the_patterns_find_who_did_what() {
    assert_eq!(
        rows(&STORY),
        [
            "Phileas Fogg / bet / half his fortune (active)",
            "A detective / took / him (active)",
            "A detective / followed / him (shared subject)",
            "Passepartout / rescued / a young widow, Aouda (active)",
            "The detective / arrested / Fogg (active)",
            "the police / caught / The real robber (passive)",
            "Aouda / married / Fogg (active)",
        ]
    );
    assert_eq!(
        rows(&[CAUGHT, WAS_CAUGHT]),
        ["The police / caught / the robber (active)", "the police / caught / The robber (passive)"]
    );
    assert_eq!(
        rows(&[DETECTIVE]),
        ["who / followed / Fogg (active)", "The detective who followed Fogg / arrested / him (active)"]
    );
    // A joined verb with a subject of its own does not take another one's.
    let rescued = (
        "Passepartout was carried off by the raiders, and Fogg rescued him.",
        "3/nsubj:pass 3/aux:pass 0/root 3/compound:prt 7/case 7/det 3/obl:agent 10/cc 10/nsubj 3/conj 10/obj",
    );
    assert_eq!(rows(&[rescued]), ["the raiders / carried / Passepartout (passive)", "Fogg / rescued / him (active)"]);
    let lost = ("Fogg was arrested and lost the bet.", "3/nsubj:pass 3/aux:pass 0/root 5/cc 3/conj 7/det 5/obj");
    assert_eq!(rows(&[lost]), ["Fogg / lost / the bet (shared subject)"]);
    // The verb it is joined to need not be the root: Fogg left the town, not Fix.
    let left = (
        "Fix thought that Fogg took the money and left the town.",
        "2/nsubj 0/root 5/mark 5/nsubj 2/ccomp 7/det 5/obj 9/cc 5/conj 11/det 9/obj",
    );
    assert_eq!(rows(&[left]), ["Fogg / took / the money (active)", "Fogg / left / the town (shared subject)"]);
    // A verb with two objects has one row.
    let paid = ("Fogg paid him gold.", "2/nsubj 0/root 2/obj 2/obj");
    assert_eq!(rows(&[paid]), ["Fogg / paid / him (active)"]);
    for none in [
        // A verb that hangs from another one by any other arc shares nothing.
        ("Fogg wanted to buy a ship.", "2/nsubj 0/root 4/mark 2/xcomp 6/det 4/obj"),
        ("Fogg was arrested in Liverpool.", "3/nsubj:pass 3/aux:pass 0/root 5/case 3/obl"),
        ("Fogg slept.", "2/nsubj 0/root"),
        ("Arrest him!", "0/root 1/obj"),
        ("Fogg and Aouda left.", "4/nsubj 3/cc 1/conj 0/root"),
    ] {
        assert_eq!(rows(&[none]), [""; 0], "{none:?}");
    }
}

/// What the lesson says about its model, held to the catalog that
/// installs it, and to the model's own manifest where it is.
#[test]
fn the_model_is_what_the_lesson_says() {
    let index = turbo_zoo::Index::builtin();
    let model = index.get(LESSON_MODEL).expect("the model is in the catalog");
    let said = says(
        "the card **Dependencies** in [Loading models](../start/loading-models.md). It is 574.0 MiB, and first you agree to the licence of its training data.",
    );
    assert_eq!(format!("{:.1} MiB", model.total_bytes() as f64 / f64::from(1 << 20)), "574.0 MiB", "{said}");
    says(&format!("If a **Model** menu appears, choose `{LESSON_MODEL}`."));
    let said = says("On the test set of the English Web Treebank this one gets 91 of 100, punctuation marks included.");
    let scores = model.attribution.as_deref().expect("the catalog says what the model was trained on");
    assert!(scores.contains("(deps): test accuracy 0.9134 (baseline 0.3322,"), "{said}: {scores}");
    says("attaches every word the way it was attached most often in the training data, gets 33.");
    says("Those are averages over a test set.");
    // The head was trained on the train file of the treebank, whose size is in the records of the same recipe.
    let said = says("The model was trained on 12,544 of its sentences.");
    let record = std::fs::read_to_string(root().join("trainer/recipes/records/ewt-1523/deps.json")).unwrap();
    assert!(record.contains("\"train\": {\n      \"sentences\": 12544,"), "{said}");

    let Some(bundle) = real_bundle(LESSON_MODEL) else { return };
    let manifest = std::fs::read_to_string(bundle.join("manifest.json")).unwrap();
    let head = manifest.split("\"kind\": \"HEAD_BIAFFINE_PARSER\"").nth(1).expect("a parser");
    let labels = head.split_once("\"labels\": [").unwrap().1.split_once(']').unwrap().0;
    let said = says("the model picks the relation of each word, one of 51.");
    assert_eq!(labels.lines().filter(|line| !line.trim().is_empty()).count(), 51, "{said}");
    let said = says("finds the best one without trying them all.");
    assert!(head.contains("\"decode\": \"DECODE_MST\""), "{said}");
}

/// Every way to give `n` words their heads so that they are a tree: each
/// word's head from 1, and 0 for the one root.
fn all_trees(n: usize) -> Vec<Vec<usize>> {
    let all = (0..(n + 1).pow(n as u32)).map(|k| (0..n).map(|d| k / (n + 1).pow(d as u32) % (n + 1)).collect());
    let leads_to_the_root = |heads: &Vec<usize>, word: usize| {
        let mut at = word;
        (0..n).any(|_| {
            at = heads[at - 1];
            at == 0
        }) && at == 0
    };
    all.filter(|heads: &Vec<usize>| {
        heads.iter().filter(|&&head| head == 0).count() == 1 && (1..=n).all(|word| leads_to_the_root(heads, word))
    })
    .collect()
}

#[test]
fn the_sums_of_the_lesson_are_right() {
    // The table of made-up scores, a row for each word. Here a score stands at the number of the head, 0 for the root.
    says("| *They* | | 5 | 1 | | *won* | 4.5 | | 4 |");
    let (they, won) = ([1.0, f64::NAN, 5.0], [4.0, 4.5, f64::NAN]);
    let trees = all_trees(2);
    let sums: Vec<f64> = trees.iter().map(|heads| they[heads[0]] + won[heads[1]]).collect();
    let said = says(
        "With *won* as the root and *They* under it, the sum is 4 + 5 = 9. The other way round it is 1 + 4.5 = 5.5.",
    );
    assert_eq!((trees, sums), (vec![vec![2, 0], vec![0, 1]], vec![9.0, 5.5]), "{said}");
    let said = says("The best place for *They* is under *won*, and the best place for *won* is under *They*.");
    let best = |scores: [f64; 3]| {
        let places = (0..3).filter(|&head| !scores[head].is_nan());
        places.max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap()
    };
    assert_eq!([best(they), best(won)], [2, 1], "{said}");
    // n words can make n^(n - 1) trees with one root.
    for n in 1..=5 {
        assert_eq!(all_trees(n).len(), n.pow(n as u32 - 1));
    }
    let said = says(
        "Two words can make two trees. Nine words can make 43,046,721, and for twenty words the number has 25 digits.",
    );
    assert_eq!((9u64.pow(8), 20u128.pow(19).to_string().len()), (43_046_721, 25), "{said}");
    says(
        "For the nine words in the first picture, count eight possible heads and one way to be the root for each word, 81 scores in all. That leaves out the full stop.",
    );
    assert_eq!(written(&[DETECTIVE]).words.len(), 9);
}

/// The opening claim: the small model gives two different stories made of
/// the same words the same score as two copies.
#[tokio::test]
async fn an_embedding_of_the_words_cannot_tell_who_followed_whom() {
    let Some(bundle) = real_bundle("potion-base-8M") else { return };
    let said = says("gives the pair 1.000, the score of a text and its own copy.");
    says("*The detective followed Fogg. Fogg followed the detective.* The same four words tell two different stories.");
    let (server, at) = serving(&[("potion-base-8M", bundle)]).await;
    let pair = [("text", "The detective followed Fogg."), ("text", "Fogg followed the detective.")];
    let out =
        cosine::run(&Settings::of(&[&[("server", at.as_str()), ("model", "potion-base-8M")][..], &pair].concat()))
            .await
            .unwrap();
    assert!(out.contains("\ncosine 1.000,"), "{said}\n{out}");
    server.stop().await;
}

/// What the lesson prints and says about single sentences, on its own model.
#[tokio::test]
async fn the_lessons_model_answers_as_the_lesson_shows() {
    let Ok(at) = std::env::var("TURBO_MANUAL_MODELS_SERVER") else {
        println!("skipped: TURBO_MANUAL_MODELS_SERVER names no server with {LESSON_MODEL}");
        return;
    };
    let of = |text: &str| Settings::of(&[("server", at.as_str()), ("model", LESSON_MODEL), ("text", text)]);
    let parsed = async |text: &str| trees::trees_of(&of(text)).await.unwrap();
    // The trees the tests of the program and of the page start from are the model's.
    for sentence in [&[DETECTIVE][..], &[CAUGHT, WAS_CAUGHT], &STORY] {
        let trees = written(sentence);
        assert_eq!(parsed(&trees.text).await, trees);
    }
    let shown = printout_after("[parse program](../examples/parse.rs)");
    assert_eq!(parse::run(&of(DETECTIVE.0)).await.unwrap(), shown);
    let shown = printout_after("--example triples -- \\");
    let story = STORY.map(|(sentence, _)| sentence);
    assert_eq!(triples::run(&of(&story.join(" "))).await.unwrap(), shown);
    // The page sends a line for each sentence, and gets the same rows.
    let lines: Vec<(&str, &str)> = story.iter().map(|line| ("text", *line)).collect();
    let block = lesson().split_once("```turbo run triples\n").unwrap().1.split_once("caption:").unwrap().0.to_owned();
    assert_eq!(block, story.map(|line| format!("text: {line}\n")).concat());
    let lines = Settings::of(&[&[("server", at.as_str()), ("model", LESSON_MODEL)][..], &lines].concat());
    assert_eq!(triples::run(&lines).await.unwrap(), shown);

    // The word of a sentence, its head and its relation, as the lesson has them.
    let arc = |trees: &Trees, word: &str| {
        let i = (0..trees.words.len()).find(|&i| trees.written(i) == word).unwrap();
        let word = &trees.words[i];
        (word.head.map(|head| trees.written(head).to_owned()), word.relation.clone())
    };
    let is = |head: &str, relation: &str| (Some(head.to_owned()), relation.to_owned());
    let telescope = parsed("Fogg saw the ship with his telescope.").await;
    let said = says(
        "*Telescope* hangs from *saw* as `obl`, because it says how he saw the ship, and the object of *saw* is *the ship*.",
    );
    assert_eq!((arc(&telescope, "telescope"), telescope.phrase(3)), (is("saw", "obl"), "the ship".into()), "{said}");
    let masts = parsed("Fogg saw the ship with two masts.").await;
    let said = says(
        "*Masts* hangs from *ship* as `nmod`, a noun that describes another noun, so the object of *saw* is now *the ship with two masts*.",
    );
    let phrase = "the ship with two masts".to_owned();
    assert_eq!((arc(&masts, "masts"), masts.phrase(3)), (is("ship", "nmod"), phrase), "{said}");
    let old = parsed("The old man the boats.").await;
    let said = says("it takes *man* for the noun, makes it the root, and finds no subject and no object.");
    assert_eq!(arc(&old, "man"), (None, "root".into()), "{said}");
    assert!(old.words.iter().all(|w| !w.relation.starts_with("nsubj") && w.relation != "obj"), "{said}");
    let is_a = parsed("Fogg is a gentleman.").await;
    let said = says("in *Fogg is a gentleman* the root is *gentleman*, and *is* hangs from it.");
    assert_eq!((arc(&is_a, "gentleman"), arc(&is_a, "is")), ((None, "root".into()), is("gentleman", "cop")), "{said}");
    let beard = parsed("Fogg paid the captain with the beard.").await;
    let said = says("the beard hangs from *paid*, as if Fogg had paid with it.");
    assert_eq!(arc(&beard, "beard"), is("paid", "obl"), "{said}");
    let spanish = parsed("El detective arrestó a Fogg en Liverpool.").await;
    let said = says("but *detective* isn't the subject in it and *Fogg* isn't the object.");
    let (detective, fogg) = (arc(&spanish, "detective").1, arc(&spanish, "Fogg").1);
    assert!(detective != "nsubj" && fogg != "obj", "{said}: {detective}, {fogg}");

    // What a row leaves out is in the tree.
    let rows = async |text: &str| triples::rows(&parsed(text).await).unwrap();
    let cells = |row: &triples::Row| [&row.who, &row.verb, &row.what].map(|cell| cell.to_lowercase());
    let said = says(
        "Put `Fogg did not rob the bank.` in the box, and the row is *Fogg, rob, the bank*. You get the same kind of row from `The detective thought that Fogg robbed the bank.`",
    );
    let (not, thought) = ("Fogg did not rob the bank.", "The detective thought that Fogg robbed the bank.");
    for (text, verb) in [(not, "rob"), (thought, "robbed"), ("Fogg didn't rob the bank.", "rob")] {
        let found: Vec<_> = rows(text).await.iter().map(cells).collect();
        assert_eq!(found, [["fogg", verb, "the bank"].map(str::to_owned)], "{said}: {text}");
    }
    let said = says("*not* hangs from *rob*, and *robbed* hangs from *thought*.");
    let hangs = (arc(&parsed(not).await, "not"), arc(&parsed(thought).await, "robbed"));
    assert_eq!(hangs, (is("rob", "advmod"), is("thought", "ccomp")), "{said}");
    let said = says("In *didn't* the *not* is part of the word");
    assert_eq!(arc(&parsed("Fogg didn't rob the bank.").await, "didn't"), is("rob", "aux"), "{said}");

    let said = says(
        "`Fogg was given a medal by the queen.` makes the row *the queen, given, Fogg*, and nobody who reads it would guess the medal.",
    );
    let medal: Vec<_> = rows("Fogg was given a medal by the queen.").await.iter().map(cells).collect();
    assert_eq!(medal, [["the queen", "given", "fogg"].map(str::to_owned)], "{said}");

    let passive = of("Fogg was given a medal.");
    assert_eq!(triples::run(&passive).await.unwrap(), "None of the three patterns matched.\n");

    // What a parser is good for.
    let said =
        says("`Fogg bought the ship.` and `The ship was bought by Fogg.` give the same buyer and the same purchase.");
    let [a, b] = &rows("Fogg bought the ship. The ship was bought by Fogg.").await[..] else { panic!("{said}") };
    assert_eq!((cells(a), cells(a)), (cells(b), ["fogg", "bought", "the ship"].map(str::to_owned)), "{said}");
    let said = says(
        "In `The screen is great but the battery died after two days.`, *screen* is the subject of *great* and *battery* is the subject of *died*",
    );
    let review = parsed("The screen is great but the battery died after two days.").await;
    assert_eq!(
        (arc(&review, "screen"), arc(&review, "battery")),
        (is("great", "nsubj"), is("died", "nsubj")),
        "{said}"
    );

    // What it asks the reader to try.
    let said = says(
        "A passive without *by* gives none, and neither does *decided to buy the ship*, because *buy* has no subject of its own.",
    );
    assert_eq!(rows("The ring was returned the next day. Fogg decided to buy the ship.").await, [], "{said}");
    let said = says("The two sentences from the top, and now they give you two different rows.");
    let [a, b] = &rows("The detective followed Fogg. Fogg followed the detective.").await[..] else { panic!("{said}") };
    assert_eq!((a.who.as_str(), a.what.as_str()), ("The detective", "Fogg"), "{said}");
    assert_eq!((b.who.as_str(), b.what.as_str()), ("Fogg", "the detective"), "{said}");
    let said = says("Two orders of the words. Who caught whom stays the same.");
    let [a, b] = &rows("The police caught the robber. The robber was caught by the police.").await[..] else {
        panic!("{said}")
    };
    assert_eq!((cells(a), cells(a)), (cells(b), ["the police", "caught", "the robber"].map(str::to_owned)), "{said}");
}
