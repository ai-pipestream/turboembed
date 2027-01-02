//! The `tokens` example, run against a real server in this process with
//! the tiny test model: the lesson's printed block in every column the
//! model does not decide, the lesson's experiments, the three layers held
//! to the library's own steps run here, the tables' sums, a few shapes
//! of text and the refusals.

use std::path::{Path, PathBuf};

use turbo_analysis::{Analyzer, Document};
use turbo_analysis_embed::SubwordAnnotator;
use turbo_analysis_layers::{Sentences, Subwords, Tokens};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::UntypedWordTokenizer;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/tokens.rs"]
mod tokens;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bundle() -> PathBuf {
    root().join("testdata/tiny-bert-bundle")
}

/// A server with the tiny test model loaded, and its address. Its
/// subwords are not the lesson's model's; its sentences and words are
/// the same.
async fn served() -> (Server, String) {
    let listen = "127.0.0.1:0".parse().unwrap();
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle().display()));
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

/// The program's printout for `text`, on the tiny model unless `extra` names one.
async fn printed(at: &str, extra: &[(&str, &str)], text: &[&str]) -> Result<String, String> {
    let mut pairs = vec![("server", at)];
    if !extra.iter().any(|(key, _)| *key == "model") {
        pairs.push(("model", "tiny-bert"));
    }
    pairs.extend_from_slice(extra);
    pairs.extend(text.iter().map(|t| ("text", *t)));
    tokens::run(&Settings::of(&pairs)).await.map_err(|why| why.to_string())
}

const JAPANESE: &str = "フォッグ氏は八十日間で世界を一周した。パスパルトゥーは彼の後を追った。";

/// The lesson's paragraph and the block it prints, read out of the
/// lesson: the first `text:` of its first `turbo run tokens` block, and
/// the `text` fence after the `cargo run` command.
fn lesson() -> (String, String) {
    let page = std::fs::read_to_string(root().join("manual/text/tokens-sentences-subwords.md")).unwrap();
    let block = &page[page.find("```turbo run tokens\n").expect("a tokens block")..];
    let line = block.lines().find_map(|l| l.strip_prefix("text: ")).expect("the block's text");
    let command = &page[page.find("--example tokens").expect("the cargo run command")..];
    assert!(command.contains(&format!("--text '{line}'")), "the command sends the block's text");
    let fence = &command[command.find("```text\n").expect("the printed block") + 8..];
    let printed = &fence[..fence.find("```").expect("the end of the printed block")];
    (line.to_owned(), printed.to_owned())
}

/// What a printout is made of: the first line's counts, then each table
/// row's cells. A cell of the word table's `text` column holds no space
/// in these samples, so cells are split at spaces, the `subwords`
/// column last and kept whole.
struct Read {
    counts: [usize; 4],
    model: String,
    sentences: Vec<Vec<String>>,
    words: Vec<Vec<String>>,
    loose: Option<String>,
}

fn read(out: &str) -> Read {
    assert!(out.ends_with('\n') && !out.ends_with("\n\n"), "one line break at the end:\n{out}");
    assert!(out.lines().all(|l| !l.ends_with(' ')), "no line ends with a space:\n{out}");
    let parts: Vec<&str> = out.split("\n\n").collect();
    let (head, model) = parts[0].split_once(", with the tokenizer of ").unwrap();
    let numbers: Vec<usize> = head.split(' ').filter_map(|w| w.trim_end_matches(',').parse().ok()).collect();
    // The first `n` cells split at spaces, then the rest of the line whole.
    let rows = |part: &str, heading: &str, n: usize| -> Vec<Vec<String>> {
        let mut lines = part.lines();
        assert_eq!(lines.next().unwrap().split_whitespace().collect::<Vec<_>>().join(" "), heading, "{out}");
        lines
            .map(|line| {
                let (mut cells, mut rest) = (Vec::new(), line);
                for _ in 0..n {
                    let trimmed = rest.trim_start();
                    let end = trimmed.find(' ').unwrap_or(trimmed.len());
                    cells.push(trimmed[..end].to_owned());
                    rest = &trimmed[end..];
                }
                cells.push(rest.trim_start().to_owned());
                cells
            })
            .collect()
    };
    Read {
        counts: numbers.try_into().expect("four counts"),
        model: model.to_owned(),
        sentences: rows(parts[1], "sentence bytes words subwords", 3),
        words: rows(parts[2], "word sentence bytes text subwords", 4),
        loose: parts.get(3).map(|l| l.trim_end().to_owned()),
    }
}

/// The three layers as the library's own steps write them, run as the
/// server runs them, with the program's table made from them.
fn library(text: &str) -> tokens::Cut {
    let subwords = SubwordAnnotator::open(&bundle()).unwrap();
    let analyzer = Analyzer::builder()
        .add(RuleSentenceDetector::new("en"))
        .add(UntypedWordTokenizer::default())
        .add(subwords)
        .build()
        .unwrap();
    let mut docs = vec![Document::new(text)];
    assert!(analyzer.run(&mut docs).iter().all(Result::is_ok));
    let doc = &docs[0];
    let (s, t, p) = (doc.get::<Sentences>().unwrap(), doc.get::<Tokens>().unwrap(), doc.get::<Subwords>().unwrap());
    let sentence = |i: usize| t.sentence.as_ref().map(|col| col[i].get() as u32);
    let word = |i: usize| p.token.as_ref().map(|col| col[i].get() as u32);
    tokens::Cut {
        text: text.to_owned(),
        sentences: s.spans.iter().map(|(_, s)| (s.start, s.end)).collect(),
        words: (t.spans.iter().enumerate())
            .map(|(i, (_, s))| tokens::Word { start: s.start, end: s.end, sentence: sentence(i) })
            .collect(),
        subwords: (p.spans.iter().enumerate())
            .map(|(i, (_, s))| tokens::Subword { start: s.start, end: s.end, id: p.ids[i], word: word(i) })
            .collect(),
    }
}

#[tokio::test]
async fn tokens_prints_the_lessons_sentences_and_words() {
    let (server, at) = served().await;
    let (paragraph, block) = lesson();
    let (want, got) = (read(&block), read(&printed(&at, &[("model", "tiny-bert")], &[&paragraph]).await.unwrap()));
    assert_eq!(want.model, "potion-base-8M");
    assert_eq!(got.model, "tiny-bert");
    // Sentences, words, bytes; the subwords are the model's.
    assert_eq!(want.counts, [3, 29, 51, 167]);
    assert_eq!([got.counts[0], got.counts[1], got.counts[3]], [3, 29, 167]);
    let but_subwords =
        |rows: &[Vec<String>], n: usize| -> Vec<Vec<String>> { rows.iter().map(|r| r[..n].to_vec()).collect() };
    assert_eq!(but_subwords(&got.sentences, 3), but_subwords(&want.sentences, 3));
    assert_eq!(but_subwords(&got.words, 4), but_subwords(&want.words, 4));
    assert_eq!(want.words[12][4], "Pass 2419, ep 12705, art 7451, out 4839", "Passepartout in the lesson");
    assert_eq!(want.loose, None);

    // The lesson's experiments.
    let sentences = |out: String| read(&out).counts[0];
    let more = format!("{paragraph} on Wednesday.");
    assert_eq!(sentences(printed(&at, &[], &[&more]).await.unwrap()), 3);
    let more = format!("{paragraph} The train was late.");
    assert_eq!(sentences(printed(&at, &[], &[&more]).await.unwrap()), 4);
    let fogg = read(&printed(&at, &[], &["Fogg's well-known punctuality cost him nothing."]).await.unwrap());
    let words: Vec<&str> = fogg.words.iter().map(|r| r[3].as_str()).collect();
    assert_eq!(words, ["Fogg's", "well", "known", "punctuality", "cost", "him", "nothing"]);
    let german = read(&printed(&at, &[], &["Herr Fogg wettete z. B. 20.000 Pfund."]).await.unwrap());
    assert_eq!(german.counts[0], 2);
    let first: Vec<&str> = german.words.iter().filter(|r| r[1] == "1").map(|r| r[3].as_str()).collect();
    assert_eq!(first, ["Herr", "Fogg", "wettete", "z"], "the first sentence's words");
    assert_eq!(german.sentences[0][1], "0..20", "the first sentence ends at `z.`");
    server.stop().await;
}

/// The server's three layers are the library's steps run here, and so is
/// every line the program prints from them.
#[tokio::test]
async fn tokens_is_the_librarys_own_cut() {
    let (server, at) = served().await;
    let (paragraph, _) = lesson();
    for text in [paragraph.as_str(), JAPANESE] {
        let cut = tokens::analyzed(&at, "tiny-bert", text).await.unwrap();
        let mine = library(text);
        assert_eq!(cut.text, text);
        assert_eq!(cut.sentences, mine.sentences, "sentences of {text}");
        assert_eq!(cut.words, mine.words, "words of {text}");
        assert_eq!(cut.subwords, mine.subwords, "subwords of {text}");
        assert!(!cut.subwords.is_empty());
        let out = printed(&at, &[("model", "tiny-bert")], &[text]).await.unwrap();
        assert_eq!(out, tokens::printout("tiny-bert", &mine).unwrap());
    }
    // The Japanese words, as the lesson counts them, with any model.
    let ja = read(&printed(&at, &[], &[JAPANESE]).await.unwrap());
    assert_eq!([ja.counts[0], ja.counts[1], ja.counts[3]], [2, 24, 105]);
    assert_eq!(ja.sentences.iter().map(|r| r[1].as_str()).collect::<Vec<_>>(), ["0..57", "57..105"]);
    assert_eq!(ja.words[0][3], "フォッグ");
    assert_eq!(ja.words[15][2..4], ["57..78", "パスパルトゥー"]);
    server.stop().await;
}

/// The sentence table counts every word once when each lies in one
/// sentence, and the word table lists each subword the server gave to
/// a word once.
#[tokio::test]
async fn tokens_tables_add_up() {
    let (server, at) = served().await;
    let (paragraph, _) = lesson();
    for text in [paragraph.as_str(), JAPANESE, "One two. Three!"] {
        let out = printed(&at, &[], &[text]).await.unwrap();
        let r = read(&out);
        let cut = tokens::analyzed(&at, "tiny-bert", text).await.unwrap();
        let inside = cut
            .words
            .iter()
            .all(|w| cut.sentences.iter().filter(|&&s| tokens::overlap((w.start, w.end), s)).count() == 1);
        assert!(inside, "{text}");
        let words: usize = r.sentences.iter().map(|row| row[2].parse::<usize>().unwrap()).sum();
        assert_eq!(words, r.counts[1], "{out}");
        // A subword is `text id`, and its text holds no space here.
        // One in round brackets is given to an earlier word.
        let mut listed = 0;
        for row in &r.words {
            if row[4] == "none" {
                continue;
            }
            let given: Vec<&str> = row[4].split(", ").filter(|p| !p.starts_with('(')).collect();
            if given.is_empty() {
                continue;
            }
            let given = given.join(" ");
            let cells: Vec<&str> = given.split(' ').collect();
            assert_eq!(cells.len() % 2, 0, "{out}");
            for id in cells.iter().skip(1).step_by(2) {
                id.parse::<i32>().unwrap();
            }
            listed += cells.len() / 2;
        }
        let given = cut.subwords.iter().filter(|p| p.word.is_some()).count();
        assert_eq!(listed, given, "{out}");
        assert_eq!(r.loose.is_some(), given < cut.subwords.len(), "{out}");
    }
    server.stop().await;
}

#[tokio::test]
async fn tokens_prints_every_shape_of_text() {
    let (server, at) = served().await;
    // One word.
    let one = printed(&at, &[], &["Fogg"]).await.unwrap();
    assert!(one.starts_with("1 sentence, 1 word and "), "{one}");
    assert!(one.contains(" in 4 bytes, with the tokenizer of tiny-bert\n"), "{one}");
    assert_eq!(one, tokens::printout("tiny-bert", &library("Fogg")).unwrap());
    let r = read(&one);
    assert_eq!(r.sentences, [["1", "0..4", "1", r.counts[2].to_string().as_str()]]);
    assert_eq!(r.words[0][..4], ["1", "1", "0..4", "Fogg"]);
    // No word: the counts and the tables' headings.
    let none = printed(&at, &[], &["£ . ! ?"]).await.unwrap();
    assert!(none.contains(" 0 words and "), "{none}");
    assert!(none.contains(" in 8 bytes, with the tokenizer of tiny-bert\n"), "{none}");
    assert!(none.contains("\n\nword  sentence  bytes  text  subwords\n"), "{none}");
    assert_eq!(none, tokens::printout("tiny-bert", &library("£ . ! ?")).unwrap());
    // Nothing at all to split still prints the first line.
    let empty = tokens::Cut { text: "  ".into(), ..Default::default() };
    let head = "0 sentences, 0 words and 0 subwords in 2 bytes, with the tokenizer of m\n";
    assert!(tokens::printout("m", &empty).unwrap().starts_with(head));
    // Two lines are one text with a line break between them.
    let two = printed(&at, &[], &["The ship left.", "It was late."]).await.unwrap();
    assert!(two.starts_with("2 sentences, 6 words and ") && two.contains(" in 27 bytes,"), "{two}");
    assert_eq!(two, tokens::printout("tiny-bert", &library("The ship left.\nIt was late.")).unwrap());
    // Japanese with a model that learned none: a word no subword touches
    // says `none`.
    let ja = printed(&at, &[], &[JAPANESE]).await.unwrap();
    let r = read(&ja);
    let cut = library(JAPANESE);
    for (i, (row, w)) in r.words.iter().zip(&cut.words).enumerate() {
        let touched = cut.subwords.iter().any(|p| tokens::overlap((p.start, p.end), (w.start, w.end)));
        assert_eq!(row[4] == "none", !touched, "word {} of\n{ja}", i + 1);
    }
    // The test model knows `は` but reads `パスパルトゥーは` as one
    // unknown subword, which the server gives to the first word it covers:
    // the line of `は` repeats it in round brackets.
    let unknown = cut.subwords.iter().find(|p| p.start == 57 && p.end == 81).expect("one subword over both words");
    assert_eq!(unknown.word, Some(15));
    assert_eq!(r.words[16][2..], ["78..81", "は", &format!("(パスパルトゥーは {})", unknown.id)], "{ja}");
    assert_eq!(ja, tokens::printout("tiny-bert", &cut).unwrap());
    server.stop().await;
}

/// Every refusal of the block comes before any call: no server is at
/// this address. A model the server does not serve is the server's
/// refusal, in its words.
#[tokio::test]
async fn tokens_refuses_what_its_block_refuses() {
    let nowhere = "http://127.0.0.1:9";
    assert_eq!(printed(nowhere, &[], &[]).await.unwrap_err(), "the block has no text: give one or more --text 'line'");
    assert_eq!(
        printed(nowhere, &[("modle", "m")], &["A ship."]).await.unwrap_err(),
        "--modle is not a setting of this block: it takes --model, --text, --server"
    );
    assert_eq!(
        printed(nowhere, &[("model", "a"), ("model", "b")], &["A ship."]).await.unwrap_err(),
        "--model is given twice: this block takes it once"
    );
    assert!(printed(nowhere, &[("model", "a")], &["A ship."]).await.is_err());
    let (server, at) = served().await;
    let why = printed(&at, &[("model", "nobody")], &["A ship."]).await.unwrap_err();
    assert!(why.contains("no model nobody is served here"), "{why}");
    server.stop().await;
}

#[test]
fn a_table_pads_in_cells_and_leaves_no_space_at_the_end() {
    let row = |cells: [&str; 3]| cells.map(str::to_owned).to_vec();
    // `フォッグ` is four wide characters: eight cells.
    let rows = [row(["1", "フォッグ", "x, y"]), row(["10", "a", "none"]), row(["11", "e\u{301}", "z"])];
    assert_eq!(
        tokens::table(&["n", "text", "end"], &rows, &[1, 2]),
        " n  text      end\n 1  フォッグ  x, y\n10  a         none\n11  e\u{301}         z\n"
    );
    assert_eq!([tokens::cells("フォッグ"), tokens::cells("八十 180821"), tokens::cells("a\u{301}")], [8, 11, 1]);
    assert_eq!(tokens::table(&["a", "b"], &[], &[]), "a  b\n");
    assert!(tokens::overlap((0, 3), (2, 5)) && !tokens::overlap((0, 3), (3, 5)));
    assert_eq!(tokens::unescaped("a\\u{AD}b\\u{D800}"), "a\u{AD}b\\u{D800}");
}

/// The lesson says how many tokens a chunk may hold in the chunking
/// lesson: the budget of that lesson's `run cuts` block.
#[test]
fn tokens_names_the_chunking_lessons_budget() {
    let page = std::fs::read_to_string(root().join("manual/text/tokens-sentences-subwords.md")).unwrap();
    let flat = page.split_whitespace().collect::<Vec<_>>().join(" ");
    let said = flat.split("a chunk may hold at most ").nth(1).expect("the lesson names the budget");
    let said: u32 = said.split(' ').next().unwrap().parse().unwrap();
    assert!(flat.contains(&format!("at most {said} tokens. Those tokens are these subwords.")), "{said}");
    let cuts = std::fs::read_to_string(root().join("manual/chunking/exact-cuts.md")).unwrap();
    let block = &cuts[cuts.find("```turbo run cuts\n").expect("a cuts block")..];
    let block = &block[..block[3..].find("```").expect("the end of the block") + 3];
    let budget = block.lines().find_map(|l| l.strip_prefix("max-tokens: ")).expect("the block's budget");
    assert_eq!(budget.parse::<u32>().unwrap(), said);
}
