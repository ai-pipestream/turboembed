//! The `models` example. Most of it runs against a real server in this
//! process with a catalog: the built-in index, an empty folder as its
//! home and a transport that fetches nothing. The server has no zoo mode
//! and no admin calls, and no test here installs, agrees to, loads or
//! unloads anything. The answers of the four real models are tested two
//! ways: each reading with small answers built here (`models/answers.rs`),
//! and the lesson's command against a server that has the models, when
//! `TURBO_MANUAL_MODELS_SERVER` names one.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use turbo_client::proto::result::CapabilitiesRequest;
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::training::turbo_catalog_service_client::TurboCatalogServiceClient;
use turbo_client::proto::training::{CatalogEntry, ListModelCatalogRequest};
use turbo_kserve::catalog::Catalog;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_scratch::Scratch;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/models.rs"]
mod models;

#[path = "models/answers.rs"]
mod answers;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the test bundles of `loaded` (name, folder under
/// `testdata`) served, with or without a catalog in the empty folder
/// `home`, and its address. The catalog's transport is `Offline`: even a
/// call that asked for a file would get none.
async fn served(home: Option<&Path>, loaded: &[(&str, &str)]) -> (Server, String) {
    let listen = "127.0.0.1:0".parse().unwrap();
    let models = loaded.iter().map(|(name, bundle)| {
        let bundle = root().join("testdata").join(bundle);
        ModelConfig::parse(&format!("name={name},bundle={},device=cpu,sessions=1", bundle.display())).unwrap()
    });
    let catalog = home.map(|home| Catalog {
        home: home.to_owned(),
        index: Arc::new(turbo_zoo::Index::builtin()),
        transport: Arc::new(turbo_zoo::Offline),
        data: None,
    });
    let serve = Serve { catalog, ..Default::default() };
    let server = Server::start(listen, models.collect(), DEFAULT_MAX_MESSAGE_BYTES, serve).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

/// A server starts with a model; the built-in steps read none.
const TINY: [(&str, &str); 1] = [("tiny-bert", "tiny-bert-bundle")];

/// An empty folder of its own for each test's catalog.
fn home(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-manual-models-{}-{name}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The built-in catalog as a server answers it.
async fn catalog() -> Vec<CatalogEntry> {
    let home = home(&format!("catalog-{:?}", std::thread::current().id()));
    let (server, at) = served(Some(&home), &TINY).await;
    let mut client = TurboCatalogServiceClient::connect(at).await.unwrap();
    let entries = client.list_model_catalog(ListModelCatalogRequest::default()).await.unwrap().into_inner().entries;
    server.stop().await;
    entries
}

fn entry<'a>(entries: &'a [CatalogEntry], id: &str) -> &'a CatalogEntry {
    entries.iter().find(|e| e.id == id).unwrap_or_else(|| panic!("the catalog has no {id}"))
}

fn page() -> String {
    std::fs::read_to_string(root().join("manual/start/loading-models.md")).unwrap()
}

/// The text after `start` in the lesson, up to the next `end`.
fn between(page: &str, start: &str, end: &str) -> String {
    let after = &page[page.find(start).unwrap_or_else(|| panic!("the lesson no longer has {start:?}")) + start.len()..];
    after[..after.find(end).unwrap_or_else(|| panic!("nothing ends {start:?}"))].to_owned()
}

/// The values of `key` in the lesson's `turbo run models` block.
fn block(key: &str) -> Vec<String> {
    let block = between(&page(), "```turbo run models\n", "```");
    let prefix = format!("{key}: ");
    block.lines().filter_map(|l| l.strip_prefix(&prefix)).map(str::to_owned).collect()
}

/// The models of the lesson's block, as the program reads them.
fn named() -> Vec<models::Named> {
    block("model").iter().map(|m| models::model_of(m).unwrap()).collect()
}

/// The lesson's command for the program, as settings for `server`: each
/// flag with its value out of the single quotes.
fn command(server: &str) -> Vec<(String, String)> {
    let command = between(&page(), "--example models -- \\\n", "\n```");
    let mut pairs = vec![("server".to_owned(), server.to_owned())];
    for line in command.lines() {
        let line = line.trim().trim_end_matches('\\').trim();
        let (flag, value) = line.split_once(' ').unwrap_or_else(|| panic!("{line} is no flag"));
        let value = value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')).expect("a quoted value");
        pairs.push((flag.strip_prefix("--").expect("a flag").to_owned(), value.to_owned()));
    }
    pairs
}

fn settings_of(pairs: &[(String, String)]) -> Settings {
    let pairs: Vec<(&str, &str)> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    Settings::of(&pairs)
}

/// The `text` fence after the lesson's command for the program.
fn fence() -> String {
    let terminal = between(&page(), "## Optional: run it from a terminal", "\n## ");
    between(&terminal, "```text\n", "```")
}

/// The rows of the lesson's table whose heading line is `heading`, under
/// its line of dashes, each cell trimmed and without its backticks.
fn rows(heading: &str) -> Vec<Vec<String>> {
    let table = between(&page(), &format!("{heading}\n"), "\n\n");
    let cells = |line: &str| line.trim_matches('|').split('|').map(|c| c.trim().replace('`', "")).collect();
    table.lines().skip(1).map(cells).collect()
}

/// The lesson says `sentence`, whatever its line breaks: a test that
/// holds a number it states quotes it, so a change of the text shows.
fn says(sentence: &str) {
    let flat = page().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
}

/// A small count as the lesson's prose writes it.
fn words(n: usize) -> &'static str {
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"][n]
}

/// The four rows the program prints under `With no model`, as the
/// lesson's table of the card states them.
fn built_in_rows() -> String {
    let table = rows("| Row | Found in the sample | How |");
    assert_eq!(table.len(), 4, "{table:?}");
    table.iter().map(|r| format!("{:<9}  {}\n", r[0].to_lowercase(), r[1])).collect()
}

/// The `yes`/`no` columns and the rest of the first table's rows, spaces
/// folded, by the program's rules from the server's own answer.
fn by_the_rules(entries: &[CatalogEntry], installed: &str, loaded: &str) -> Vec<String> {
    named()
        .iter()
        .map(|m| {
            let e = entry(entries, &m.id);
            let asks: Vec<&str> = e.terms.iter().map(|t| t.licence.as_str()).collect();
            let asks = if asks.is_empty() { "nothing".to_owned() } else { asks.join(" and ") };
            let size = models::size(e.total_bytes);
            format!("{} {size} {} {} {asks} {installed} {loaded}", e.id, e.files.len(), e.licence)
        })
        .collect()
}

fn folded(lines: &str) -> Vec<String> {
    lines.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect()
}

/// The lesson's command, its block and the settings the block gives a
/// program are the same.
#[test]
fn the_lessons_command_is_its_block() {
    let mut want = vec![("text".to_owned(), block("text")[0].clone())];
    want.push(("question".to_owned(), block("question")[0].clone()));
    for line in block("model") {
        let mut words = line.split(' ');
        let (id, kind) = (words.next().unwrap(), words.next().unwrap());
        want.push(("model".to_owned(), format!("{id} {kind}")));
        assert!(line.ends_with('.'), "the card has no sentence: {line}");
    }
    assert_eq!(command("x")[1..], want[..]);
    assert_eq!(named().len(), 4);
}

#[tokio::test]
async fn before_any_install_the_program_prints_the_lessons_block_and_changes_nothing() {
    let home = home("block");
    let (server, at) = served(Some(&home), &TINY).await;
    let out = models::run(&settings_of(&command(&at))).await.unwrap();
    // A user who has agreed to nothing is asked what anyone is asked.
    let mut as_reader = command(&at);
    as_reader.push(("user".to_owned(), "reader".to_owned()));
    assert_eq!(models::run(&settings_of(&as_reader)).await.unwrap(), out);
    server.stop().await;
    // The program wrote nothing into the catalog's folder.
    let left: Vec<_> = std::fs::read_dir(&home).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert!(left.is_empty(), "the catalog's folder holds {left:?}");
    assert_eq!(out, fence(), "the lesson's printed block is not what the program prints");
}

/// The program has no call that changes the server.
#[test]
fn the_program_sends_nothing_that_changes_the_server() {
    let source = std::fs::read_to_string(root().join("manual/examples/models.rs")).unwrap();
    for call in ["install_model", "record_licence", "revoke_licence", "load_bundle"] {
        assert!(!source.contains(call), "the program has {call}");
    }
}

#[tokio::test]
async fn the_output_before_any_install_is_the_lessons_numbers() {
    let home = home("rules");
    let (server, at) = served(Some(&home), &TINY).await;
    let out = models::run(&settings_of(&command(&at))).await.unwrap();
    says("it has no people at all: Phileas Fogg and Passepartout are not in the table");
    answers::no_person_is_found(&at, &block("text")[0]).await;
    server.stop().await;
    let entries = catalog().await;
    let head =
        format!("The catalog has {} entries. 4 of them are named here: 1.77 GiB, none installed.", entries.len());
    let mut want = vec![head, String::new(), models::HEADINGS.join(" ")];
    want.extend(by_the_rules(&entries, "no", "no"));
    let (table, found) = out.split_once("\nWith no model, the server finds in the sample:\n\n").expect("two parts");
    assert_eq!(folded(table), want, "{out}");
    // The built-in part letter for letter, and nothing after it.
    assert_eq!(found, built_in_rows(), "{out}");

    // The table's alignment: a number ends where its heading ends, a
    // word starts where its heading starts.
    let lines: Vec<&str> = table.lines().skip(2).collect();
    let at_of = |word: &str| lines[0].find(word).unwrap();
    for line in &lines[1..] {
        for word in ["size", "files"] {
            let end = at_of(word) + word.len();
            assert!(line.as_bytes()[end - 1] != b' ' && line.as_bytes()[end] == b' ', "{word} in {line}");
        }
        for word in ["its own licence", "asks you to agree to", "installed", "loaded"] {
            let at = at_of(word);
            assert!(line.as_bytes()[at - 1] == b' ' && line.as_bytes()[at] != b' ', "{word} in {line}");
        }
    }
}

#[tokio::test]
async fn a_row_that_finds_nothing_says_so_and_each_value_has_its_form() {
    let home = home("found");
    let (server, at) = served(Some(&home), &TINY).await;
    let found = async |text: &str| {
        let out = models::run(&Settings::of(&[("server", &at), ("text", text), ("model", "x pos")])).await.unwrap();
        out.split_once("in the sample:\n\n").unwrap().1.to_owned()
    };
    assert_eq!(
        found("Nothing here.").await,
        "sentences  1\nplaces     none in this sample\ndates      none in this sample\nmoney      none in this sample\n"
    );
    // A length of time is no date; a time with its day is one.
    let out = found("We left London for London at 5 pm on 3 May 2020 for two hours, $1,234.50 poorer.").await;
    assert_eq!(
        out,
        "sentences  1\nplaces     London, London\ndates      5 pm on 3 May 2020 (2020-05-03T17)\n\
         money      $1,234.50 (1,234.50 USD)\n"
    );
    // The list has an Alice and a Mary, and both are people here.
    let out = found("Alice was beginning to get very tired of reading. Mary Ann left Paris.").await;
    assert!(out.starts_with("sentences  2\nplaces     Paris\n"), "{out}");
    server.stop().await;
}

#[tokio::test]
async fn the_lessons_numbers_are_the_catalogs() {
    let entries = catalog().await;
    let named = named();
    let four: Vec<&CatalogEntry> = named.iter().map(|m| entry(&entries, &m.id)).collect();
    // The catalog's size and the four's together.
    let together: u64 = four.iter().map(|e| e.total_bytes).sum();
    says(&format!(
        "The catalog has {} entries, and these four are {} together.",
        entries.len(),
        models::size(together)
    ));
    says(&format!("It lists all {} entries", entries.len()));
    // The table of the cards, row by row in the block's order.
    let cards = rows("| Card | Model | Size | Its own licence | Asks you to agree to |");
    assert_eq!(cards.len(), four.len(), "{cards:?}");
    let titles = ["Embeddings", "Part of speech", "Dependencies", "Lemmas"];
    for ((row, e), title) in cards.iter().zip(&four).zip(titles) {
        let asks = models::asks(e, false).replace("CC-BY-SA-", "CC BY-SA ");
        let want = [title, &e.id, &models::size(e.total_bytes), &e.licence, &asks];
        assert_eq!(row[..], want, "{}", e.id);
    }
    // The kinds of licence.
    let classes: Vec<(&str, bool)> = four.iter().map(|e| (e.licence_class.as_str(), e.terms.is_empty())).collect();
    assert_eq!(classes[..2], [("CLASS_PERMISSIVE", true); 2]);
    assert_eq!(classes[2..], [("CLASS_SHARE_ALIKE", false); 2]);
    says("The first two model cards here are of this kind.");
    says("The last two cards here are of this kind.");
    says("None of the four here is of this kind.");
    let local = entries.iter().filter(|e| e.licence_class == "CLASS_LOCAL_ONLY").count();
    says(&format!("The catalog has {local} of them."));
    // The part of speech model's own accuracy.
    says("accuracy on its own test set as 0.9617");
    assert!(four[1].attribution.contains("test accuracy 0.9617"), "{}", four[1].attribution);
    for e in &four {
        assert!(e.files.iter().any(|f| f.path == "manifest.json"), "{} has no manifest.json and cannot load", e.id);
    }
    says("The server can run GLiNER, and the catalog has it, but only as its authors publish it.");
    let gliner: Vec<_> = entries.iter().filter(|e| e.id.contains("-gliner-")).collect();
    assert!(!gliner.is_empty() && gliner.iter().all(|e| e.files.iter().all(|f| f.path != "manifest.json")));
    assert_eq!((named[0].name.as_str(), named[1].name.as_str()), ("potion-base-8M", named[1].id.as_str()));
}

#[tokio::test]
async fn the_first_cards_files_are_the_lessons() {
    let entries = catalog().await;
    let potion = entry(&entries, "minishlab-potion-base-8m");
    let files = rows("| File | Bytes |");
    let listed: Vec<(String, String)> = files.iter().map(|r| (r[0].clone(), r[1].clone())).collect();
    let served: Vec<(String, String)> =
        potion.files.iter().map(|f| (f.path.clone(), models::grouped(&f.size.to_string()))).collect();
    assert_eq!(listed, served, "the table under \"What a click does\"");
    let sum: u64 = potion.files.iter().map(|f| f.size).sum();
    assert_eq!(sum, potion.total_bytes);
    let sum = models::grouped(&sum.to_string());
    says(&format!("admitted, with {sum} bytes to fetch."));
    says(&format!("all {sum} bytes were verified"));
    says(&format!("one bar for each of the model's {} files.", words(potion.files.len())));
    // One message admits, two for each file, one verifies, one names the folder.
    says(&format!("card that was {} messages.", words(3 + 2 * potion.files.len())));
}

/// The gazetteer's size, from its own file: a data row is a line that is
/// neither empty nor a `#` comment, of eleven fields.
#[test]
fn the_list_of_cities_is_as_long_as_the_lesson_says() {
    let table = std::fs::read_to_string(root().join("analysis/geo/data/naturalearth-populated-places.txt")).unwrap();
    let data: Vec<&str> = table.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    assert!(data.iter().all(|l| l.split(';').count() == 11));
    says(&format!("a list of {} cities", models::grouped(&data.len().to_string())));
}

/// Every kind of card tried, on test bundles served under the lesson's
/// names: each result's heading in the order of the `--model` flags, and
/// nothing for a model that is not served or not in the catalog.
#[tokio::test]
async fn each_named_model_that_is_served_is_tried() {
    let ids: Vec<String> = named().iter().map(|m| m.id.clone()).collect();
    let heads = "tiny-bert-heads-bundle";
    let loaded =
        [("potion-base-8M", "tiny-bert-bundle"), (&ids[1], heads), (&ids[2], heads), (&ids[3], heads), ("x", heads)];
    let home = home("tried");
    let (server, at) = served(Some(&home), &loaded).await;
    let headings = |out: &str| -> Vec<String> {
        out.lines()
            .filter_map(|l| l.split_once(": ").filter(|(n, _)| !n.contains(' ')))
            .map(|(n, _)| n.into())
            .collect()
    };
    let mut pairs = command(&at);
    pairs.push(("model".to_owned(), "x pos".to_owned()));
    let out = models::run(&settings_of(&pairs)).await.unwrap();
    let want = ["potion-base-8M", &ids[1], &ids[2], &ids[3]];
    assert_eq!(headings(&out), want, "{out}");
    assert!(out.contains("potion-base-8M: \"How much money did he bet?\" is closest to sentence"), "{out}");
    assert!(out.contains(&format!("\n{}: the first sentence, with the model's tag", ids[1])), "{out}");
    assert!(out.contains(&format!("\n{}: the first sentence as a tree", ids[2])), "{out}");
    assert!(out.contains(" of 42 words ") || out.contains("all 42 words "), "{out}");
    let rows = folded(&out);
    assert!(rows[3..7].iter().all(|r| r.ends_with(" no yes")), "loaded, not installed: {out}");
    // The other way round, the results are the other way round.
    pairs.reverse();
    let back = models::run(&settings_of(&pairs)).await.unwrap();
    assert_eq!(headings(&back), want.iter().rev().copied().collect::<Vec<_>>(), "{back}");
    server.stop().await;

    // Only the embeddings model served: its result alone.
    let (server, at) = served(Some(&home), &loaded[..1]).await;
    let out = models::run(&settings_of(&command(&at))).await.unwrap();
    assert_eq!(headings(&out), ["potion-base-8M"], "{out}");
    server.stop().await;
}

#[tokio::test]
async fn the_refusals() {
    // No server is at this address, and none is asked.
    let said = async |pairs: &[(&str, &str)]| {
        let mut all = vec![("server", "http://127.0.0.1:9")];
        all.extend_from_slice(pairs);
        models::run(&Settings::of(&all)).await.unwrap_err().to_string()
    };
    let text = ("text", "A cat.");
    assert_eq!(said(&[("model", "a pos")]).await, "The block has no sample: give --text 'sentences'.");
    assert_eq!(said(&[text]).await, "The block names no model: give --model 'ID KIND' for each model.");
    assert_eq!(
        said(&[text, ("model", "a embeddings")]).await,
        "The block has no question for its embeddings model: give --question 'sentence'."
    );
    assert_eq!(
        said(&[text, ("model", "a=one pos"), ("model", "b lemmas"), ("model", "a lemmas")]).await,
        "a is named twice: name each model once."
    );
    assert_eq!(
        said(&[text, ("model", "a=one")]).await,
        "--model a=one has no kind: write embeddings, pos, dependencies or lemmas after the id."
    );
    assert_eq!(
        said(&[text, ("model", "a Tags words.")]).await,
        "--model a Tags words. has the kind Tags: a kind is embeddings, pos, dependencies or lemmas."
    );
    assert_eq!(
        said(&[text, ("model", "=n pos")]).await,
        "--model =n pos names no catalog id: it starts ID or ID=NAME."
    );
    assert_eq!(
        said(&[text, ("model", "a pos"), ("modle", "b")]).await,
        "--modle is not a setting of this block: it takes --model, --question, --text, --user, --server"
    );
    // An id the catalog lacks is a row of its own, left out of the sums.
    let home = home("refusals");
    let (server, at) = served(Some(&home), &TINY).await;
    let run = async |models_: &[&str]| {
        let mut pairs = vec![("server", at.as_str()), text];
        pairs.extend(models_.iter().map(|m| ("model", *m)));
        models::run(&Settings::of(&pairs)).await.unwrap()
    };
    let out = run(&["nobody-has-this pos", "minishlab-potion-base-8m lemmas"]).await;
    let first = out.lines().next().unwrap();
    assert!(
        first.ends_with("1 of them is named here: 29.5 MiB, none installed. 1 id named here is not in the catalog."),
        "{out}"
    );
    let row: Vec<&str> = out.lines().nth(3).unwrap().split("  ").map(str::trim).filter(|c| !c.is_empty()).collect();
    assert_eq!(row, ["nobody-has-this", "not in the catalog", "-", "-", "-", "-", "-"], "{out}");
    let none = run(&["nobody pos", "nor-this pos"]).await;
    assert!(none.contains(" None of them is named here. 2 ids named here are not in the catalog.\n"), "{none}");
    server.stop().await;
    // A server without a catalog: one plain sentence.
    let (server, at) = served(None, &TINY).await;
    let pairs = [("server", at.as_str()), text, ("model", "a pos")];
    assert_eq!(models::run(&Settings::of(&pairs)).await.unwrap_err().to_string(), models::NO_CATALOG);
    server.stop().await;
}

#[test]
fn a_size_reads_as_the_page_prints_it() {
    for (bytes, said) in [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1.0 KiB"),
        (1536, "1.5 KiB"),
        // A half rounds up, as the page's toFixed does on an exact quotient.
        (1280, "1.3 KiB"),
        (1_075, "1.0 KiB"),
        (1_310_720, "1.3 MiB"),
        (1_048_575, "1024.0 KiB"),
        (30_981_519, "29.5 MiB"),
        (614_722_484, "586.2 MiB"),
        (1 << 30, "1.00 GiB"),
        (1_896_120_005, "1.77 GiB"),
        (5 * (1 << 30) / 8, "640.0 MiB"),
        (u64::MAX, "17179869184.00 GiB"),
    ] {
        assert_eq!(models::size(bytes), said, "{bytes}");
    }
}

/// What a card asks, as the page's `licencesOf` and `andList` make it:
/// each licence once, in order, `A, B and C`.
#[test]
fn what_an_entry_asks_is_listed_as_the_page_lists_it() {
    use turbo_client::proto::training::LicenceTerms;
    let terms = |names: &[&str]| -> Vec<LicenceTerms> {
        names.iter().map(|n| LicenceTerms { licence: (*n).to_owned(), text: String::new() }).collect()
    };
    let of = |anyone: &[&str], missing: &[&str]| CatalogEntry {
        terms: terms(anyone),
        missing_terms: terms(missing),
        ..Default::default()
    };
    assert_eq!(models::asks(&of(&[], &[]), false), "nothing");
    assert_eq!(models::asks(&of(&["A"], &[]), false), "A");
    assert_eq!(models::asks(&of(&["A"], &[]), true), "nothing");
    assert_eq!(models::asks(&of(&["A", "B"], &["B"]), true), "B");
    assert_eq!(models::asks(&of(&["A", "B", "A"], &[]), false), "A and B");
    assert_eq!(models::asks(&of(&["A", "B", "C"], &[]), false), "A, B and C");
}

/// The lesson's command on a server that has the four models installed
/// and loaded: the whole output, built from the lesson's own tables and
/// tree, and the lesson's other statements about what the models answer.
/// It only reads and runs them.
#[tokio::test]
async fn the_real_models_answer_what_the_lesson_says() {
    let Ok(server) = std::env::var("TURBO_MANUAL_MODELS_SERVER") else {
        println!("skipped: TURBO_MANUAL_MODELS_SERVER names no server with the lesson's four models");
        return;
    };
    let entries = catalog().await;
    let named = named();
    let [potion, pos, deps, lemma] = [0, 1, 2, 3].map(|i| named[i].name.clone());
    let out = models::run(&settings_of(&command(&server))).await.unwrap();

    let table = |heading: &[&str], rows: &[Vec<String>], right: &[bool]| {
        let heading: Vec<String> = heading.iter().map(|h| (*h).to_owned()).collect();
        models::table(&heading, rows, right)
    };
    let cards: Vec<Vec<String>> = named
        .iter()
        .map(|m| models::row(&m.id, Some(entry(&entries, &m.id)), false, true))
        .map(|mut row| {
            row[5] = "yes".to_owned();
            row
        })
        .collect();
    let scores = rows("| Sentence | Cosine similarity to the question |");
    let question = &block("question")[0];
    says("Sentence 2 is the one about the bet, and it scores highest.");
    // The lesson's tags, word by word, in the order of the first sentence.
    let tags = rows("| Word | Tag | Meaning |");
    let sample = block("text")[0].clone();
    let first = sample.split_inclusive('.').next().unwrap();
    let tagged: Vec<String> = first
        .trim_end_matches('.')
        .split(' ')
        .map(|w| {
            let row = tags.iter().find(|r| r[0].split(", ").any(|listed| listed == w));
            format!("{w} {}", row.unwrap_or_else(|| panic!("no tag for {w}"))[1])
        })
        .collect();
    says("All twelve are right.");
    assert_eq!(tagged.len(), 12);
    let tree = between(&page(), "as a tree:\n\n```text\n", "```");
    let lemma_rows = rows("| Word | Lemma |");
    let many = words(lemma_rows.len());
    says(&format!("{}{} of the sample's 42 words are not in that form", many[..1].to_uppercase(), &many[1..]));
    let want = format!(
        "The catalog has {} entries. 4 of them are named here: 1.77 GiB, all installed.\n\n{}\n\
         With no model, the server finds in the sample:\n\n{}\n\
         {potion}: \"{question}\" is closest to sentence 2.\n\n{}\n\
         {pos}: the first sentence, with the model's tag after each word.\n\n{}\n\n\
         {deps}: the first sentence as a tree, each word under the word it depends on.\n\n{tree}\n\
         {lemma}: {} of 42 words are not in their dictionary form.\n\n{}",
        entries.len(),
        table(&models::HEADINGS, &cards, &models::RIGHT),
        built_in_rows(),
        table(&["sentence", "cosine similarity"], &scores, &[false, true]),
        tagged.join(", "),
        lemma_rows.len(),
        table(&["word", "lemma"], &lemma_rows, &[false, false]),
    );
    println!("{out}");
    assert_eq!(out, want);
    // Every label of the tree is explained under it.
    let labels = rows("| Label | Meaning |");
    for line in tree.lines() {
        let label = line.split_whitespace().last().unwrap();
        assert!(labels.iter().any(|r| r[0] == label), "{label} has no meaning");
    }

    // The vectors' width, as the server answers it.
    says("a vector of 256 numbers");
    let mut analysis = AnalysisServiceClient::connect(server.clone()).await.unwrap();
    let served = analysis.capabilities(CapabilitiesRequest::default()).await.unwrap().into_inner().bundles;
    assert_eq!(served.iter().find(|b| b.name == potion).unwrap().widths, [256]);

    // The change the lesson asks the reader to try.
    says("Type **Who was waiting in India?**");
    says("The scores are now 0.076, 0.053 and 0.444. Sentence 3 wins");
    let mut pairs = command(&server);
    pairs.iter_mut().find(|(k, _)| k == "question").unwrap().1 = "Who was waiting in India?".to_owned();
    let other = models::run(&settings_of(&pairs)).await.unwrap();
    let heading = ["sentence", "cosine similarity"];
    let scores = [["1", "0.076"], ["2", "0.053"], ["3", "0.444"]].map(|r| r.map(str::to_owned).to_vec());
    let want = format!(
        "{potion}: \"Who was waiting in India?\" is closest to sentence 3.\n\n{}",
        table(&heading, &scores, &[false, true])
    );
    assert!(other.contains(&want), "{other}");

    // The two tags the lesson calls wrong, in the other sentences.
    says(
        "*eighty* is tagged NN, a noun, where CD is right, and *boarded* is tagged JJ, an adjective, where it is a verb.",
    );
    let (right, all, wrong) = answers::tags_against_the_right_ones(&server, &sample, &pos).await;
    assert_eq!(wrong, ["eighty NN", "boarded JJ"]);
    says(&format!("That is {right} right out of {all}."));
    // Words that differ by a capital alone are not listed, though the
    // model lowers them.
    says("such as *He* and *In*, are left out of the list");
    answers::capitals(&server, &sample, &lemma).await;
}
