//! The `lemmas` example, run against a real server in this process with
//! the small test model that has the same heads: which model the program
//! picks, what it prints for the answer, and the stems, which no model
//! decides. The lesson's lemmas are those of a model of 618.5 MiB whose
//! licence a user has to agree to, which no test does for them. So the
//! lesson's printout and what it says of single words are held on a
//! server that has the model, when `TURBO_MANUAL_MODELS_SERVER` names
//! one. What the lesson says about the model itself is in the catalog,
//! and in the model's manifest where that is.

use std::path::{Path, PathBuf};

use turbo::head::edit_tree::EditTree;
use turbo::manifest::{HeadKind, Manifest};
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    LemmaAnnotation, PosTagAnnotation, SpanFragment, StemAnnotation, StopwordFlagAnnotation, TypedAnnotation,
    TypedDocumentResult, TypedLayer,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/lemmas.rs"]
mod lemmas;

use lemmas::Word;

const LESSON_MODEL: &str = "turbo-en-ewt-syntax-modernbert-base-1";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The lesson's model, to read and not to load: under the folder of real
/// bundles the browser runs name (`TURBO_E2E_LESSON_BUNDLES`), else under
/// `.lessons/bundles` of this checkout. None when neither holds it.
fn lesson_bundle() -> Option<PathBuf> {
    let folder =
        std::env::var_os("TURBO_E2E_LESSON_BUNDLES").map_or_else(|| root().join(".lessons/bundles"), PathBuf::from);
    let bundle = folder.join(LESSON_MODEL);
    if bundle.join("manifest.json").is_file() {
        return Some(turbo_pins::require(bundle));
    }
    eprintln!("skipped: no {LESSON_MODEL} bundle in {}; set TURBO_E2E_LESSON_BUNDLES", folder.display());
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
    std::fs::read_to_string(root().join("manual/text/stems-lemmas-stopwords.md")).unwrap()
}

/// The lesson says `sentence`, whatever its line breaks.
fn says(sentence: &str) -> String {
    let flat = lesson().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
    format!("the lesson says: {sentence}")
}

/// The text of the lesson's `turbo run lemmas` block, and the program's
/// printout for it.
fn shown() -> (String, String) {
    let page = lesson();
    let block = page.split_once("```turbo run lemmas\ntext: ").expect("a lemmas block").1;
    let after = page.split_once("[lemmas program](../examples/lemmas.rs)").expect("the link to the program").1;
    let printed = after.split_once("```text\n").unwrap().1.split_once("```").unwrap().0;
    (block.lines().next().unwrap().to_owned(), printed.to_owned())
}

async fn printed(at: &str, text: &str) -> String {
    lemmas::run(&Settings::of(&[("server", at), ("text", text)])).await.unwrap()
}

/// The rows of a printout, each as its cells: the word, its tag, its stem and its lemma.
fn rows(out: &str) -> Vec<Vec<String>> {
    let cells = |line: &str| line.split_whitespace().map(str::to_owned).collect();
    out.lines().skip(3).take_while(|line| !line.is_empty()).map(cells).collect()
}

/// An annotation: where it starts and ends, and what it says.
type Mark = (u32, u32, Option<Value>);

/// A typed answer about `text` with `layers`, each its name and its annotations.
fn answer(text: &str, layers: Vec<(&str, Vec<Mark>)>) -> TypedDocumentResult {
    let annotation = |(start, end, value): Mark| TypedAnnotation {
        spans: vec![SpanFragment { start, end, ..Default::default() }],
        value,
        ..Default::default()
    };
    let layer = |(id, all): (&str, Vec<_>)| TypedLayer {
        id: id.into(),
        annotations: all.into_iter().map(annotation).collect(),
        ..Default::default()
    };
    TypedDocumentResult { raw_text: text.into(), layers: layers.into_iter().map(layer).collect(), ..Default::default() }
}

/// The program takes the first model with both heads, and prints a row
/// for every word that is not a stopword. The stems are the lesson's:
/// they come from rules, whatever the model says.
#[tokio::test]
async fn lemmas_picks_a_model_that_has_them_and_prints_a_row_for_each_word() {
    let models = [("embeds", testdata("tiny-bert-bundle")), ("tags", testdata("tiny-bert-heads-bundle"))];
    let (server, at) = serving(&models).await;
    let (text, shown) = shown();
    let out = printed(&at, &text).await;
    assert!(out.starts_with("30 words: 15 stopwords, and 15 others with 14 stems and "), "{out}");
    let words_and_stems = |out: &str| rows(out).iter().map(|row| (row[0].clone(), row[2].clone())).collect::<Vec<_>>();
    assert_eq!(words_and_stems(&out), words_and_stems(&shown), "{}", says("The stem `monei` would only puzzle them."));
    assert!(out.lines().all(|line| !line.ends_with(' ')), "no line ends with a space:\n{out}");
    // The model named is the one that is asked.
    let named = [("server", at.as_str()), ("text", text.as_str()), ("model", "tags")];
    assert_eq!(lemmas::run(&Settings::of(&named)).await.unwrap(), out);
    let other = [("server", at.as_str()), ("text", text.as_str()), ("model", "nobody")];
    let why = lemmas::run(&Settings::of(&other)).await.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    // Every row is what the server's own layers say of that word.
    let typed = lemmas::analyzed(&at, "tags", &text).await.unwrap();
    let kept: Vec<Word> = lemmas::words(&typed).unwrap().into_iter().filter(|word| !word.stopword).collect();
    let want: Vec<Vec<String>> = kept.into_iter().map(|w| vec![w.written, w.tag, w.stem, w.lemma]).collect();
    assert_eq!(rows(&out), want);
    // Letters of two bytes before a word do not shift it.
    let accents = printed(&at, "Zoë left the café early.").await;
    assert_eq!(rows(&accents).iter().map(|row| row[0].as_str()).collect::<Vec<_>>(), ["Zoë", "left", "café", "early"]);
    server.stop().await;
}

#[tokio::test]
async fn a_command_that_cannot_run_says_why() {
    let (server, at) = serving(&[("embeds", testdata("tiny-bert-bundle"))]).await;
    let of = |pairs: &[(&str, &str)]| Settings::of(&[&[("server", at.as_str())], pairs].concat());
    for (pairs, why) in [
        (
            vec![("text", "a")],
            format!("no model of the server at {at} gives both parts of speech and lemmas: load one that does"),
        ),
        (vec![], "the block has no text: give one or more --text 'line'".to_owned()),
        (
            vec![("text", "a"), ("language", "en")],
            "--language is not a setting of this block: it takes --model, --text, --server".to_owned(),
        ),
    ] {
        assert_eq!(lemmas::run(&of(&pairs)).await.unwrap_err().to_string(), why);
    }
    server.stop().await;
    // With no server there, the failure says so and nothing hangs.
    assert!(lemmas::run(&of(&[("text", "a")])).await.is_err());
}

/// A word has what each layer says at its own place, in whatever order
/// the layer is, and an answer without one of the layers is refused by
/// the layer's name.
#[test]
fn a_word_has_what_stands_at_its_place() {
    let tag = |tag: &str| Some(Value::PosTag(PosTagAnnotation { tag: tag.into(), ..Default::default() }));
    let lemma = |lemma: &str| Some(Value::Lemma(LemmaAnnotation { lemma: lemma.into(), ..Default::default() }));
    let stem = |stem: &str| Some(Value::Stem(StemAnnotation { stem: stem.into(), ..Default::default() }));
    let stop = |is_stopword| Some(Value::StopwordFlag(StopwordFlagAnnotation { is_stopword, ..Default::default() }));
    // The apostrophe is three bytes long.
    let text = "wasn’t fine";
    let layers = vec![
        ("turbo:tokens", vec![(0, 8, None), (9, 13, None)]),
        ("turbo:stopwords", vec![(0, 8, stop(false)), (9, 13, stop(true))]),
        ("turbo:stems", vec![(0, 8, stem("wasn’t")), (9, 13, stem("fine"))]),
        ("turbo:pos", vec![(9, 13, tag("ADJ")), (0, 8, tag("AUX"))]),
        ("turbo:lemmas", vec![(9, 13, lemma("fine")), (0, 8, lemma("be"))]),
    ];
    let word = |written: &str, stopword, tag: &str, lemma: &str| Word {
        written: written.into(),
        stopword,
        stem: written.into(),
        tag: tag.into(),
        lemma: lemma.into(),
    };
    let want = [word("wasn’t", false, "AUX", "be"), word("fine", true, "ADJ", "fine")];
    assert_eq!(lemmas::words(&answer(text, layers.clone())).unwrap(), want);
    for missing in 0..5 {
        let mut some = layers.clone();
        let (id, _) = some.remove(missing);
        assert_eq!(lemmas::words(&answer(text, some)).unwrap_err(), format!("the answer has no {id} layer"));
    }
    // A place that is not one of the text is refused, not a panic.
    let past = vec![("turbo:tokens", vec![(0, 5, None)])];
    let rest = ["turbo:stopwords", "turbo:stems", "turbo:pos", "turbo:lemmas"].map(|id| (id, Vec::new()));
    let why = lemmas::words(&answer(text, [past, rest.to_vec()].concat())).unwrap_err();
    assert_eq!(why, "a word is not in the text");
}

/// Capitals do not tell two stems or two lemmas apart, and the lines
/// under the table are there only when something is shared.
#[test]
fn a_printout_names_what_is_shared() {
    let word = |written: &str, tag: &str, stem: &str, lemma: &str| Word {
        written: written.into(),
        tag: tag.into(),
        stem: stem.into(),
        lemma: lemma.into(),
        stopword: tag == "DET",
    };
    let text = [
        word("The", "DET", "the", "the"),
        word("Saw", "NOUN", "Saw", "saw"),
        word("saw", "VERB", "saw", "see"),
        word("seen", "VERB", "seen", "see"),
        word("sees", "VERB", "see", "see"),
    ];
    assert_eq!(
        lemmas::printed(&text),
        "5 words: 1 stopword, and 4 others with 3 stems and 2 lemmas\n\n\
         word  tag   stem  lemma\n\
         Saw   NOUN  Saw   saw\n\
         saw   VERB  saw   see\n\
         seen  VERB  seen  see\n\
         sees  VERB  see   see\n\n\
         the stem Saw has 2 lemmas: saw, see\n\
         the lemma see has 3 stems: saw, seen, see\n"
    );
    let one = lemmas::printed(&text[3..4]);
    assert_eq!(
        one,
        "1 word: 0 stopwords, and 1 other with 1 stem and 1 lemma\n\n\
         word  tag   stem  lemma\nseen  VERB  seen  see\n"
    );
}

/// What the lesson says about its model, held to the catalog that
/// installs it, and to the model's own list of edits where it is.
#[test]
fn the_model_is_what_the_lesson_says() {
    let index = turbo_zoo::Index::builtin();
    let model = index.get(LESSON_MODEL).expect("the model is in the catalog");
    says(&format!("The one here is `{LESSON_MODEL}`, and it reads English."));
    let size = format!("{:.1} MiB", model.total_bytes() as f64 / f64::from(1 << 20));
    let said = says("It is 618.5 MiB, and you agree to its licence first.");
    assert_eq!(size, "618.5 MiB", "{said}");
    let said = says("On its test set the model gets 95.6% right, punctuation marks included.");
    let scores = model.attribution.as_deref().expect("the catalog says what the model was trained on");
    assert!(scores.contains("(lemma): test accuracy 0.9564 (baseline 0.9503,"), "{said}");
    says("A simple rule that never looks at the sentence gets 95.0%");
    // The catalog has the totals alone. The record of a head trained on
    // the same words counts the new ones among them, for that head and
    // for the same rule.
    says("A separate training run on the same texts shows where the model earns its place.");
    let said = says(
        "For words that weren't in the training data it gets 76.8% right, and the simple rule 64.3%. For all the \
         others the rule is slightly ahead, 98.1% to 97.3%.",
    );
    let record = std::fs::read_to_string(root().join("trainer/recipes/records/ewt-1523/lemma.json")).unwrap();
    let [model, rule] = ["\"model\": {", "\"baseline\": {"].map(|part| {
        let part = record.split_once("\"eval\": {").unwrap().1.split_once(part).unwrap().1;
        ["words", "correct", "unseen_words", "unseen_correct"].map(|name| {
            let rest = part.split_once(&format!("\"{name}\": ")).unwrap().1;
            rest.split([',', '\n']).next().unwrap().parse::<f64>().unwrap()
        })
    });
    let share = |[words, right, new, new_right]: [f64; 4]| [new_right / new, (right - new_right) / (words - new)];
    let ([new, known], [rule_new, rule_known]) = (share(model), share(rule));
    let percent = [new, rule_new, rule_known, known].map(|share| format!("{:.1}%", 100.0 * share));
    assert_eq!(percent, ["76.8%", "64.3%", "98.1%", "97.3%"], "{said}");

    let Some(bundle) = lesson_bundle() else { return };
    let manifest = Manifest::parse(&std::fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    let head = manifest.heads.iter().find(|head| head.kind == HeadKind::EditTreeLemmatizer).expect("a lemma head");
    let edits = &head.labels;
    let said = says("It learned 1,064 edits from sentences that people had marked up");
    assert_eq!(edits.len(), 1064, "{said}");
    let said = says("replace *went* with *go*, cut off *ed*, or put *ave* where *ft* is.");
    for edit in ["(s 'went' 'go')", "(m 0 2 () (s 'ed' ''))", "(m 0 2 () (s 'ft' 'ave'))"] {
        assert!(edits.iter().any(|e| e == edit), "{said} {edit}");
    }
    // Every edit that can be made on a word, made by the library.
    let trees: Vec<EditTree> = edits.iter().map(|edit| EditTree::parse(edit).unwrap()).collect();
    let makes = |word: &str, lemma: &str| trees.iter().any(|tree| tree.apply(word).as_deref() == Some(lemma));
    let said = says("the edit they need isn't among the 1,064. None of them makes *flee* of *fled*,");
    assert!(!makes("fled", "flee"), "{said}");
    for (word, lemma, said) in [
        ("left", "leave", "That last one makes *leave* of *left*."),
        ("running", "run", "And sometimes it has the right edit and picks another."),
        ("mice", "mouse", "and it makes *mouse* of it. It knows the edit, but doesn't always pick it."),
    ] {
        let said = says(said);
        assert!(makes(word, lemma), "{said}");
    }
}

/// What the lesson prints and says about single words, on its own model.
#[tokio::test]
async fn the_lessons_model_answers_as_the_lesson_shows() {
    let Ok(at) = std::env::var("TURBO_MANUAL_MODELS_SERVER") else {
        println!("skipped: TURBO_MANUAL_MODELS_SERVER names no server with {LESSON_MODEL}");
        return;
    };
    let (text, shown) = shown();
    assert_eq!(printed(&at, &text).await, shown, "the lesson's block under `lemmas program` is the program's output");

    // The texts it asks the reader to try, and what it says of them.
    let row = |cells: [&str; 4]| cells.map(str::to_owned).to_vec();
    for (text, said, want) in [
        (
            "They were better players and they played better.",
            "The first *better* is an adjective with the lemma *good*, and the second an adverb with the lemma *well*.",
            vec![row(["better", "ADJ", "better", "good"]), row(["better", "ADV", "better", "well"])],
        ),
        (
            "He found that the city was founded by sailors.",
            "Both verbs have the stem `found`, but their lemmas are *find* and *found*.",
            vec![row(["found", "VERB", "found", "find"]), row(["founded", "VERB", "found", "found"])],
        ),
        (
            "The cat caught the mice.",
            "The model leaves *mice* as it is.",
            vec![
                row(["cat", "NOUN", "cat", "cat"]),
                row(["caught", "VERB", "caught", "catch"]),
                row(["mice", "NOUN", "mice", "mice"]),
            ],
        ),
        (
            "He left London.",
            "This is the first sentence of the example, without *at night*, and now the model gets it wrong. It \
             still sees that *left* is a verb, but the lemma it gives is *left*, not *leave*.",
            vec![row(["left", "VERB", "left", "left"])],
        ),
    ] {
        let said = says(&format!("- `{text}` {said}"));
        let out = printed(&at, text).await;
        assert!(want.iter().all(|row| rows(&out).contains(row)), "{said}\n{out}");
    }
    // A text, a word of it, the lemma it gets, and where the lesson says so.
    let sentence =
        "In \"he left the train\" it is a form of *leave*, and in \"his left hand\" it is a word of its own.";
    for (text, word, lemma, said) in [
        ("went", "went", "went", "Send it *went* by itself and you get *went* back."),
        ("running shoes", "running", "runne", "Send it *running shoes* and you get `runne` and `shoes`."),
        ("running shoes", "shoes", "shoes", "Send it *running shoes* and you get `runne` and `shoes`."),
        ("They fled the city.", "fled", "fle", "the model cuts off only the *d*, and the lemma is `fle`."),
        ("She was running home.", "running", "run", "In `She was running home.` it makes *run* of *running*,"),
        ("Running is fun.", "Running", "runne", "and in `Running is fun.` it makes `runne`."),
        (
            "She was running home",
            "running",
            "runne",
            "take the full stop off `She was running home.`, and you get `runne`",
        ),
        (
            "I saw three mice in the kitchen.",
            "mice",
            "mouse",
            "`I saw three mice in the kitchen.`, and it makes *mouse*",
        ),
        (
            "The team played better than ever.",
            "better",
            "good",
            "The model often gets the adverb wrong: try `The team played better than ever.`",
        ),
        (
            "cities",
            "cities",
            "city",
            "a search for *cities* becomes `city`, while the text that says *cities* is filed under `citi`.",
        ),
        ("he left the train", "left", "leave", sentence),
        ("his left hand", "left", "left", sentence),
    ] {
        let said = says(said);
        let rows = rows(&printed(&at, text).await);
        assert_eq!(rows.iter().find(|row| row[0] == word).unwrap()[3], lemma, "{said}");
    }
}
