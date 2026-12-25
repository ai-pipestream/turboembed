//! The `stems` example, run against a real server in this process (it
//! must serve a model to start; the call reads none): the lesson's
//! printout, what the lesson says each of its searches finds, the stems
//! in its text and its table, the languages it counts, and the refusals.

use std::path::{Path, PathBuf};

use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_stem::NormalizationProfiles;
use turbo_stopword::{StopwordLanguage, StopwordList};

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/stems.rs"]
mod stems;

use stems::{LANGUAGES, Word, words};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the tiny test model loaded, and its address. A server
/// starts with a model; `AnalyzeQuery` reads none.
async fn served() -> (Server, String) {
    let bundle = root().join("testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle.display()));
    let listen = "127.0.0.1:0".parse().unwrap();
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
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

/// The settings of the lesson's `turbo run stems` blocks, in order, as
/// the program takes them: the English text, the French one, the Finnish
/// one and Hamlet's line.
fn blocks() -> Vec<Vec<(String, String)>> {
    let page = lesson();
    let settings = |block: &str| {
        let block = block.split("```").next().unwrap();
        let pairs = block.lines().filter_map(|line| line.split_once(": "));
        let pairs = pairs.filter(|(key, _)| ["text", "query", "language"].contains(key));
        pairs.map(|(key, value)| (key.to_owned(), value.to_owned())).collect()
    };
    page.split("```turbo run stems\n").skip(1).map(settings).collect()
}

/// What the program prints for `block`, with `language` in place of its own when it is given.
async fn printed(at: &str, block: &[(String, String)], language: Option<&str>) -> String {
    let mut pairs = vec![("server", at)];
    pairs.extend(block.iter().map(|(key, value)| (key.as_str(), value.as_str())));
    if let Some(other) = language {
        pairs.iter_mut().filter(|(key, _)| *key == "language").for_each(|pair| pair.1 = other);
    }
    stems::run(&Settings::of(&pairs)).await.unwrap()
}

/// The stems of `text`, a word each, in the order of the text.
async fn stems_of(at: &str, text: &str, language: &str) -> Vec<String> {
    words(at, text, language).await.unwrap().into_iter().map(|word| word.stem).collect()
}

/// The start of a printout: the counts and what the search finds.
fn head(out: &str) -> &str {
    out.split_once("\n\nstem ").expect("the stems come after what the search finds").0
}

#[tokio::test]
async fn stems_prints_the_lessons_block() {
    let (server, at) = served().await;
    let page = lesson();
    let after = page.split_once("[stems program](../examples/stems.rs)").expect("the link to the program").1;
    let shown = after.split_once("```text\n").unwrap().1.split_once("```").unwrap().0;
    let out = printed(&at, &blocks()[0], None).await;
    assert_eq!(out, shown, "the lesson's block under `stems program` is the program's output");
    assert!(out.lines().all(|line| !line.ends_with(' ')), "no line ends with a space:\n{out}");
    // Eleven words of the 21 are not their own stem, and the page's first answer says so.
    let english = blocks().swap_remove(0);
    let text = &english.iter().find(|(key, _)| key == "text").unwrap().1;
    let all = words(&at, text, "en").await.unwrap();
    assert_eq!(all.iter().filter(|word| !word.stopword && word.stem != word.folded).count(), 11);
    // With no language named the program takes the first one, English.
    let bare: Vec<_> = english.into_iter().filter(|(key, _)| key != "language").collect();
    assert_eq!(printed(&at, &bare, None).await, out);
    server.stop().await;
}

#[tokio::test]
async fn each_search_finds_what_the_lesson_says() {
    let (server, at) = served().await;
    let blocks = blocks();
    assert_eq!(blocks.len(), 4);

    says("In the first text, 17 of the 38 words turned pale.");
    let english = printed(&at, &blocks[0], None).await;
    assert!(english.starts_with("38 words: 17 stopwords, "), "{english}");

    says("*Voyagé*, *voyageait* and *voyage* are filed under `voyag`. *Voyageurs*, the travellers, are not");
    let french = printed(&at, &blocks[1], None).await;
    let found = "search for \"voyages\"\n  as it is written: nothing\n  by its stem: voyagé, voyageait, voyage";
    assert_eq!(head(&french), format!("29 words: 13 stopwords, and 16 others with 14 stems\n\n{found}"));
    assert!(
        french.contains("\nvoyageur ") && french.lines().any(|l| l.split_whitespace().eq(["voyageur", "voyageurs"]))
    );

    // The search gets the rules of its language too: the English ones leave this word whole.
    let mut other = blocks[1].clone();
    other.iter_mut().filter(|(key, _)| key == "query").for_each(|pair| pair.1 = "voyageait".to_owned());
    let found = "search for \"voyageait\"\n  as it is written: voyageait\n  by its stem: voyagé, voyageait, voyage";
    assert!(head(&printed(&at, &other, None).await).ends_with(found));

    let said = says(
        "*voyageait* keeps its ending, and the search finds two words instead of three. None of the French words is on \
         the English list of stopwords either",
    );
    let french = printed(&at, &blocks[1], Some("en")).await;
    let found = "search for \"voyages\"\n  as it is written: nothing\n  by its stem: voyagé, voyage";
    assert_eq!(head(&french), format!("29 words: 0 stopwords, and 29 others with 24 stems\n\n{found}"), "{said}");
    for word in ["il", "ne"] {
        assert!(french.contains(&format!("\n{word} ")), "{said}\n{french}");
    }
    assert!(french.lines().any(|l| l.split_whitespace().eq(["voyageait", "voyageait"])), "{said}\n{french}");

    let said = says("Compared as whole words, *juna* matches 1 of the 15. By its stem it matches 9. The other six are");
    let finnish = printed(&at, &blocks[2], None).await;
    assert_eq!(
        finnish,
        "15 words: 0 stopwords, and 15 others with 2 stems\n\n\
         search for \"juna\"\n  as it is written: juna\n  \
         by its stem: juna, junan, junaa, junassa, junasta, junaan, junalla, junalta, junat\n\n\
         stem  words\n\
         juna  juna, junan, junaa, junassa, junasta, junaan, junalla, junalta, junat\n\
         jun   junien, junia, junissa, junista, juniin, junilla\n",
        "{said}"
    );

    let said = says("one of the best-known lines in English is one word long: *question*.");
    let hamlet = printed(&at, &blocks[3], None).await;
    assert_eq!(
        hamlet,
        "10 words: 9 stopwords, and 1 other with 1 stem\n\n\
         search for \"to be or not to be\"\n  as it is written: to ×2, be ×2, or, not\n  \
         by its stem: nothing, because every word of the search is a stopword\n\n\
         stem      words\n\
         question  question\n",
        "{said}"
    );
    server.stop().await;
}

/// The words in `*…*` and the ones in `` `…` `` of a piece of the lesson.
fn marked(text: &str, mark: char) -> Vec<String> {
    text.split(mark).skip(1).step_by(2).map(str::to_owned).collect()
}

#[tokio::test]
async fn every_stem_in_the_lesson_is_the_servers() {
    let (server, at) = served().await;
    // The table: the words of a row have the stems of its next cell.
    let page = lesson();
    let table = page.split_once("\n## Where stemming goes wrong\n").unwrap().1.split_once("\n## ").unwrap().0;
    let mut rows = 0;
    for row in table.lines().filter(|line| line.starts_with('|') && line.contains('`')) {
        let cells: Vec<&str> = row.split('|').collect();
        let (named, stems) = (marked(cells[2], '*'), marked(cells[3], '`'));
        let mut got = stems_of(&at, &named.join(" "), "en").await;
        got.dedup();
        assert_eq!(got, stems, "{row}");
        rows += 1;
    }
    assert_eq!(rows, 4, "{table}");

    says("*eighty* is filed under `eighti`, *every* under `everi`");
    assert_eq!(stems_of(&at, "eighty every Phileas", "en").await, ["eighti", "everi", "philea"]);
    says("*Travel*, *traveller* and *travelled* all have the stem `travel`.");
    assert_eq!(stems_of(&at, "Travel traveller travelled", "en").await, ["travel"; 3]);
    let said = says("they leave *money* alone");
    assert_eq!(stems_of(&at, "money", "en").await, ["money"], "{said}");
    let said = says("so *l'éléphant* and *éléphant* both get the stem `eleph`.");
    assert_eq!(stems_of(&at, "l'éléphant éléphant", "fr").await, ["eleph"; 2], "{said}");
    let said = says("The French and Italian rules take a shortened article off,");
    let [with, without] = stems_of(&at, "l'elefante elefante", "it").await.try_into().unwrap();
    assert_eq!(with, without, "{said}");
    let said = says("*D'água*, \"of water\", gets the stem `d'agu` while *água* gets `agu`,");
    assert_eq!(stems_of(&at, "d'água água", "pt").await, ["d'agu", "agu"], "{said}");

    let said = says("No rule about endings helps with irregular words. *Went*, *gone* and *go* have three stems, and");
    assert_eq!(stems_of(&at, "went gone go", "en").await, ["went", "gone", "go"], "{said}");
    let said = says("*mouse* and *mice* have two.");
    assert_eq!(stems_of(&at, "mouse mice", "en").await, ["mous", "mice"], "{said}");
    let said = says("here *universe* and *university* share the stem `univers`");
    assert_eq!(stems_of(&at, "universe university", "en").await, ["univers"; 2], "{said}");

    // The text the reader is asked to put in the first example.
    let said = says("Put `Tea is an import, and tea is important.` in the text box and search for *import*.");
    let tea = [("text", "Tea is an import, and tea is important."), ("query", "import")];
    let tea = tea.map(|(key, value)| (key.to_owned(), value.to_owned()));
    let out = printed(&at, &tea, None).await;
    assert!(head(&out).ends_with("as it is written: import\n  by its stem: import, important"), "{said}\n{out}");
    server.stop().await;
}

#[tokio::test]
async fn the_stopwords_are_what_the_lesson_says() {
    let (server, at) = served().await;
    let stops = |words: Vec<Word>| words.into_iter().filter(|word| word.stopword).map(|word| word.written);
    let said = says("*The*, *he*, *in* and *of* are **stopwords**");
    let text = "The he in of";
    assert!(stops(words(&at, text, "en").await.unwrap()).eq(text.split(' ')), "{said}");
    let said = says("A search for the band The Who comes up empty in the same way");
    assert!(stops(words(&at, "The Who", "en").await.unwrap()).eq(["The", "Who"]), "{said}");
    let said = says("*flights to London* means the same as *flights from London*");
    let mut kept = Vec::new();
    for query in ["flights to London", "flights from London"] {
        let all = words(&at, query, "en").await.unwrap();
        kept.push(all.into_iter().filter(|word| !word.stopword).map(|word| word.stem).collect::<Vec<_>>());
    }
    assert_eq!((&kept[0], kept[0].len()), (&kept[1], 2), "{said}");
    server.stop().await;
}

#[tokio::test]
async fn the_server_has_the_languages_the_lesson_counts() {
    let stemmers = NormalizationProfiles::supported_languages();
    // Norwegian has a code for each of its written forms and one for both, and one set of rules.
    let said = says("The server has stemmers for 20 languages.");
    let norwegian = ["nob", "nno", "nor"];
    assert!(norwegian.iter().all(|code| stemmers.contains(code)), "{said}");
    assert_eq!(stemmers.iter().filter(|code| !norwegian.contains(code)).count() + 1, 20, "{said}");
    let said = says("The server has a list of them for each of 11 languages.");
    assert_eq!(StopwordLanguage::ALL.len(), 11, "{said}");
    let said = says("The **Language** box offers the ten that also have a list of stopwords.");
    let both = StopwordLanguage::ALL.into_iter().filter(|language| stemmers.contains(&language.iso639_3()));
    let mut both: Vec<&str> = both.map(StopwordLanguage::iso639_1).collect();
    let mut offered = LANGUAGES.to_vec();
    both.sort_unstable();
    offered.sort_unstable();
    assert_eq!(offered, both, "{said}");

    // The server marks the words of each language's own list, among them
    // some that are not on the English one.
    let (server, at) = served().await;
    let english = StopwordList::bundled(StopwordLanguage::English);
    for language in StopwordLanguage::ALL.into_iter().filter(|language| *language != StopwordLanguage::English) {
        let own = StopwordList::bundled(language).words().iter();
        let own: Vec<&str> = own.copied().filter(|word| !english.contains(word)).take(20).collect();
        let text = own.join(" , ");
        let (code, mut marks) = (language.iso639_1(), Vec::new());
        for asked in [code, "en"] {
            let all = words(&at, &text, asked).await.unwrap();
            marks.push((all.iter().filter(|word| word.stopword).count(), all.len()));
        }
        let [(its, all), (as_english, _)] = marks[..] else { panic!("{marks:?}") };
        assert!(all >= 20 && its == all, "{code}: {its} of {all} words are marked: {text}");
        assert_eq!(as_english, 0, "{code}: {text}");
    }
    server.stop().await;
}

/// A setting that cannot be read is refused before any call is made.
#[tokio::test]
async fn a_command_that_cannot_run_says_why() {
    // No server is at this address, and none is asked.
    let nowhere = ("server", "http://127.0.0.1:9");
    let of = |pairs: &[(&str, &str)]| Settings::of(&[&[nowhere], pairs].concat());
    for (pairs, why) in [
        (vec![("query", "a")], "the block has no text: give one or more --text 'line'"),
        (vec![("text", "a")], "the block has no query: give --query 'word'"),
        (
            vec![("text", "a"), ("query", "a"), ("language", "sv")],
            "--language is sv, and it must be one of en, da, nl, fi, fr, de, it, pt, ru, es",
        ),
        (
            vec![("text", "a"), ("query", "a"), ("lang", "en")],
            "--lang is not a setting of this block: it takes --language, --query, --text, --server",
        ),
        (vec![("text", "a"), ("query", "a"), ("query", "b")], "--query is given twice: this block takes it once"),
    ] {
        assert_eq!(stems::run(&of(&pairs)).await.unwrap_err().to_string(), why);
    }
    // With no server there, the failure says so and nothing hangs.
    assert!(stems::run(&of(&[("text", "a"), ("query", "a")])).await.is_err());
}

/// The words of a stem are listed once each, whatever their capitals,
/// with how often they are there, and a search that finds nothing says so.
#[test]
fn a_printout_counts_the_words_it_lists() {
    let word = |written: &str, stem: &str, stopword: bool| Word {
        written: written.to_owned(),
        folded: written.to_lowercase(),
        stem: stem.to_owned(),
        stopword,
    };
    let text = [
        word("Trains", "train", false),
        word("and", "and", true),
        word("trains", "train", false),
        word("Paris", "pari", false),
        word("train", "train", false),
        word("PARIS", "pari", false),
        word("ship", "ship", false),
    ];
    assert_eq!(
        stems::printed("the Train", &text, &[word("the", "the", true), word("Train", "train", false)]),
        "7 words: 1 stopword, and 6 others with 3 stems\n\n\
         search for \"the Train\"\n  as it is written: train\n  by its stem: trains ×2, train\n\n\
         stem   words\n\
         train  trains ×2, train\n\
         pari   Paris ×2\n\
         ship   ship\n"
    );
    let out = stems::printed("bus", &text[..1], &[word("bus", "bus", false)]);
    assert_eq!(
        out,
        "1 word: 0 stopwords, and 1 other with 1 stem\n\n\
         search for \"bus\"\n  as it is written: nothing\n  by its stem: nothing\n\n\
         stem   words\ntrain  Trains\n"
    );
    let out = stems::printed("?!", &text[..1], &[]);
    assert!(out.contains("  by its stem: nothing, because the search has no words\n"), "{out}");
}
