//! The `money` example, run against a real server in this process (it must
//! serve a model to start; the steps that find money read none): the
//! lesson's printout, the amounts of its report by the sign and by what the
//! rest of the text says, the rules and the sources. The texts that stay
//! undecided or come out wrong are in `tests/money/texts.rs`, and the
//! rates, their days and the request in `tests/money/rates.rs`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{CurrencySource, MoneyCurrency, TypedDocumentResult};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::pii::{analyzed, layer};
use turbo_manual_examples::{Settings, samples};
use turbo_numeric::EcbRates;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/money.rs"]
mod money;

#[path = "money/rates.rs"]
mod rates;
#[path = "money/texts.rs"]
mod texts;

type Given = Vec<(String, String)>;

/// The file of rates that the lesson starts its server with.
const RATES: &str = "examples/manual/ecb-rates.csv";
/// The day that the lesson gives its short texts.
const DAY: &str = "2026-12-24";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> String {
    std::fs::read_to_string(root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// A server with the tiny test model and the lesson's rates, or none.
async fn served(rates: Option<&str>) -> (Server, String) {
    let bundle = root().join("testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle.display()));
    let exchange_rates = rates.map(|path| Arc::new(EcbRates::parse(&read(path)).unwrap()));
    let serve = Serve { exchange_rates, ..Serve::default() };
    let listen = "127.0.0.1:0".parse().unwrap();
    let server = Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, serve).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

fn lesson() -> String {
    read("manual/values/currencies.md")
}

/// The words of a page on one line.
fn flat(page: &str) -> String {
    page.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The lesson says `sentence`, whatever its line breaks.
fn says(sentence: &str) {
    assert!(flat(&lesson()).contains(sentence), "the lesson no longer says: {sentence}");
}

/// The settings of the lesson's `run money` blocks, in order, without the caption and the picture.
fn blocks() -> Vec<Given> {
    let settings = |block: &str| {
        let pairs = block.split("```").next().unwrap().lines().filter_map(|line| line.split_once(": "));
        let pairs = pairs.filter(|(key, _)| !["caption", "image"].contains(key));
        pairs.map(|(key, value)| (key.to_owned(), value.to_owned())).collect()
    };
    lesson().split("```turbo run money\n").skip(1).map(settings).collect()
}

/// The settings `given` with `key` set to `value`.
fn with(given: &Given, key: &str, value: &str) -> Given {
    let mut given: Given = given.iter().filter(|(k, _)| k != key).cloned().collect();
    given.push((key.into(), value.into()));
    given
}

fn settings(at: &str, given: &Given) -> Settings {
    let mut pairs = vec![("server", at)];
    pairs.extend(given.iter().map(|(key, value)| (key.as_str(), value.as_str())));
    Settings::of(&pairs)
}

/// What the program prints for these settings.
async fn printed(at: &str, given: &Given) -> String {
    money::run(&settings(at, given)).await.unwrap()
}

/// The table that the program prints, as rows of cells, its headings first.
async fn table(at: &str, given: &Given) -> Vec<Vec<String>> {
    let out = printed(at, given).await;
    let row = |line: &str| line.split("  ").map(str::trim).filter(|cell| !cell.is_empty()).map(str::to_owned).collect();
    out.lines().take_while(|line| !line.is_empty()).map(row).collect()
}

/// One row of the table for the amount `words`, each cell after a space.
async fn row(at: &str, given: &Given, words: &str) -> String {
    let rows = table(at, given).await;
    let rows: Vec<String> = rows.iter().filter(|cells| cells[0] == words).map(|cells| cells.join(" ")).collect();
    assert_eq!(rows.len(), 1, "{words} is in the text once: {rows:?}");
    rows[0].clone()
}

/// The reason that the program prints for the undecided amount `words`.
async fn reason(at: &str, given: &Given, words: &str) -> String {
    let out = printed(at, given).await;
    let start = format!("{words} is undecided: ");
    let its: Vec<&str> = out.lines().filter_map(|line| line.strip_prefix(&start)).collect();
    assert_eq!(its.len(), 1, "one line for {words}:\n{out}");
    its[0].to_owned()
}

/// The server's answer itself.
async fn answer(at: &str, given: &Given) -> TypedDocumentResult {
    let settings = settings(at, given);
    let text = match settings.one("sample") {
        Some(_) => samples::sample(&settings).unwrap().1,
        None => settings.all("text").join("\n"),
    };
    analyzed(at, money::request(&text, &settings).unwrap()).await.unwrap()
}

/// The names of the text that count for `country`, in their order, each with its kind.
async fn names(at: &str, given: &Given, country: &str) -> Vec<[String; 2]> {
    let answer = answer(at, given).await;
    let text = match given.iter().find(|(key, _)| key == "text") {
        Some((_, text)) => text.clone(),
        None => read("demo/static/samples/texts/flood_levy.txt"),
    };
    let places = layer(&answer, "turbo:locations").unwrap();
    let mut names = Vec::new();
    // The answer also has a layer of the cities by themselves.
    let entities = answer.layers.iter().find(|l| l.id == "turbo:entities" && l.instance.is_empty()).unwrap();
    for a in &entities.annotations {
        let Some(Value::Entity(entity)) = &a.value else { continue };
        // A city has its country from the place that is found for it.
        let place = places.iter().find(|p| p.spans == a.spans).and_then(|p| match &p.value {
            Some(Value::Place(place)) => Some(place.country_code.clone()),
            _ => None,
        });
        let its =
            if entity.country_code().is_empty() { place.unwrap_or_default() } else { entity.country_code().into() };
        if its == country {
            let words = &text[a.spans[0].start as usize..a.spans[0].end as usize];
            names.push([words.to_owned(), entity.kind.clone()]);
        }
    }
    names
}

/// How often the text names each country for sure, and in how many sentences: `CA 2 in 2, US 1 in 1`.
async fn named(at: &str, given: &Given) -> String {
    let answer = answer(at, given).await;
    let evidence = money::evidence(&answer).unwrap();
    let mut named: Vec<_> = evidence.names.iter().map(|n| (n.sure, n.sentences, n.country_code.clone())).collect();
    named.sort_by(|a, b| b.cmp(a));
    let named: Vec<String> =
        named.iter().map(|(sure, sentences, country)| format!("{country} {sure} in {sentences}")).collect();
    named.join(", ")
}

#[tokio::test]
async fn the_program_prints_what_the_lesson_shows() {
    let (server, at) = served(Some(RATES)).await;
    let page = lesson();
    let after = page.split_once("--example money -- \\\n").expect("a command for the program").1;
    let (lines, after) = after.split_once("```\n").unwrap();
    let setting = |line: &str| {
        let (key, value) = line.trim().trim_end_matches(" \\").split_once(' ').unwrap();
        (key.trim_start_matches("--").to_owned(), value.trim_matches('\'').to_owned())
    };
    let given: Given = lines.lines().map(setting).collect();
    let shown = after.split_once("```text\n").unwrap().1.split_once("```").unwrap().0;
    let out = printed(&at, &given).await;
    assert_eq!(out, shown, "the lesson's printout of the program");
    assert!(out.lines().all(|line| !line.ends_with(' ')), "no line ends with a space:\n{out}");
    // It is the last example of the page, with the home country that the lesson tells the reader to choose.
    let sorted = |mut given: Given| {
        given.sort();
        given
    };
    let last = blocks().pop().unwrap();
    let plain: Given = given.iter().filter(|(key, _)| key != "home-country").cloned().collect();
    assert_eq!(sorted(given), sorted(with(&last, "home-country", "US")));
    says("This is the story from Perth, with its home country:");
    assert_eq!(row(&at, &plain, "$118").await, "$118 undecided not converted DEFAULT 0");
    let line = format!("$118 is undecided: {}", reason(&at, &plain, "$118").await);
    says(&format!("Without `--home-country US`, the program doesn't convert `$118`, and it says why: `{line}`."));
    server.stop().await;
}

#[tokio::test]
async fn by_the_sign_eight_of_the_nine_amounts_are_in_us_dollars() {
    let (server, at) = served(None).await;
    let report = &blocks()[0];
    let rows: Vec<String> = table(&at, report).await.iter().map(|cells| cells.join(" ")).collect();
    let bare = ["$50,000", "$50,000", "$100,000", "$100,000", "$60,000", "$1", "$100,000", "$5"];
    let want: Vec<String> = bare.iter().map(|words| format!("{words} USD")).collect();
    assert_eq!(rows[..2], ["amount currency", "A$50,000 AUD"]);
    assert_eq!(rows[2..], want);
    says("The server finds nine amounts of money in the report.");
    says("## Nine amounts, eight of them wrong");
    says("`A$50,000` has an A in front, so it's in Australian dollars.");
    says(
        "caption: Nine amounts of money in a news report about Australia, eight of them read as US dollars because no letter stands before the sign.",
    );
    assert!(bare.iter().all(|words| words.starts_with('$')));
    says("The other eight have a **bare** `$`, one with no letter in front");
    says("summary: See why a program takes the dollars in a news report about Australia for US dollars,");
    says("The step that ran here, `turbo-numeric:money`, reads every bare `$` as US dollars.");
    says("three letters from the ISO 4217 standard: `AUD` for the Australian dollar, `USD` for the US dollar.");
    assert!(read("docs/money.md").contains("three-letter ISO 4217 currency codes"));
    says("So the server is wrong eight times.");
    // The first sentence of the lesson is one of the report's.
    says("people who earn less than `$50,000` a year don't have to pay a new tax");
    let text = flat(&read("demo/static/samples/texts/flood_levy.txt"));
    let exempt =
        "Exemptions to the flood relief fund will be given to those who are income earners of less than $50,000";
    assert!(text.contains(exempt), "{text}");
    // Amounts in words are not among the nine.
    says(
        "The report has more amounts in words, such as *three billion dollars*. The server reads only the ones in digits.",
    );
    assert!(text.contains("three billion dollars"), "{text}");
    server.stop().await;
}

/// The countries of the lesson's first lines write their own dollars with a bare sign.
#[tokio::test]
async fn the_same_sign_is_the_money_of_many_countries() {
    let (server, at) = served(None).await;
    let price = vec![("text".into(), "It costs $5.".into()), ("step".into(), money::STEPS[1].into())];
    for (country, dollar) in [("US", "USD"), ("AU", "AUD"), ("CA", "CAD"), ("SG", "SGD")] {
        let home = with(&price, "home-country", country);
        assert_eq!(row(&at, &home, "$5").await, format!("$5 {dollar} GIVEN 0.9"));
    }
    says(
        "The United States writes its dollars with a `$`, but so do Australia, Canada, Singapore and many other countries.",
    );
    server.stop().await;
}

#[tokio::test]
async fn the_rest_of_the_report_shows_that_they_are_australian() {
    let (server, at) = served(None).await;
    let report = &blocks()[1];
    let rows = table(&at, report).await;
    assert_eq!(rows[0].join(" "), "amount currency decided by confidence");
    assert_eq!(rows[1].join(" "), "A$50,000 AUD WRITTEN 1");
    assert_eq!(rows.len(), 1 + 9);
    assert!(rows[2..].iter().all(|cells| cells[1..].join(" ") == "AUD DOCUMENT 0.8"), "{rows:?}");
    says("and finds `A$50,000`. The two agree, so it takes the eight bare amounts for Australian dollars too");
    // The names, and the table that has them.
    assert_eq!(named(&at, report).await, "AU 6 in 4");
    says(
        "That makes six for Australia, in four sentences, and the text names no other country. Then the server looks for amounts",
    );
    let found = names(&at, report, "AU").await;
    let page = lesson();
    let its = page.split_once("| As written |").unwrap().1.lines().skip(2).take_while(|line| line.starts_with('|'));
    let what =
        [("the country", "location"), ("a state of Australia", "location"), ("words for its people", "nationality")];
    let mut sum = 0;
    for (line, (what, kind)) in its.zip(what) {
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        let written: Vec<&str> = cells[0].split(", ").collect();
        let its: Vec<_> = found.iter().filter(|[words, _]| written.contains(&words.as_str())).collect();
        assert_eq!((cells[1], cells[2]), (what, its.len().to_string().as_str()), "{line}");
        assert!(its.iter().all(|[_, its]| its == kind), "{its:?}");
        sum += its.len();
    }
    assert_eq!((sum, found.len()), (6, 6), "{found:?}");
    says("The names of countries, states and cities count, and so do words such as *Australian*:");
    says(
        "the Prime Minister of Australia, the floods in Queensland. And the report says it once itself, with `A$50,000`",
    );
    let text = flat(&read("demo/static/samples/texts/flood_levy.txt"));
    assert!(text.contains("The Prime Minister of Australia") && text.contains("Queensland floods"), "{text}");
    assert_eq!(text.matches("A$").count(), 1);
    says("caption: The report names Australia six times and writes A$50,000 once, so the other eight amounts turn");
    server.stop().await;
}

#[tokio::test]
async fn a_bare_dollar_needs_all_three_things() {
    let (server, at) = served(None).await;
    let of = |text: &str| vec![("text".into(), text.into()), ("step".into(), money::STEPS[1].into())];
    let decided = of("Shares of Australian miner Orex rose 2 percent to A$14.20. \
         Iron ore, the main export of Australia, rose to $118 a tonne.");
    assert_eq!(row(&at, &decided, "$118").await, "$118 AUD DOCUMENT 0.8");
    says("A bare `$` gets the currency of another amount only when three things are true:");
    says("1. The first amount in dollars says whose they are, as `A$50,000` does.");
    let after = of("Iron ore, the main export of Australia, rose to $118 a tonne. \
         Shares of Australian miner Orex rose 2 percent to A$14.20.");
    // Dollars in words are an amount in dollars too.
    let in_words = of("A share of Australian miner Orex was 5 dollars, and rose 2 percent to A$14.20. \
         Iron ore, the main export of Australia, rose to $118 a tonne.");
    says(
        "2. The text names the country of that currency in at least two sentences, and more often than any other country.",
    );
    assert!(flat(&read("docs/money.md")).contains(
        "names the country of that currency in at least two sentences, and with more names than any other country has"
    ));
    assert_eq!(named(&at, &decided).await, "AU 2 in 2");
    let once = of("Shares of Australian miner Orex rose 2 percent to A$14.20. Iron ore rose to $118 a tonne.");
    assert_eq!(named(&at, &once).await, "AU 1 in 1");
    let together =
        of("Shares of Australian miner Orex of Perth rose 2 percent to A$14.20. Iron ore rose to $118 a tonne.");
    assert_eq!(named(&at, &together).await, "AU 2 in 1");
    let seldom = of("Shares of Australian miner Orex rose 2 percent to A$14.20. Australia sells its iron to Germany. \
         Mills in Berlin want more of it. One in Munich has closed. Iron ore rose to $118 a tonne.");
    assert_eq!(named(&at, &seldom).await, "DE 3 in 3, AU 2 in 2");
    says("3. Nothing in the text points to another country with a dollar of its own.");
    let other = of("Shares of Australian miner Orex rose 2 percent to A$14.20. \
         In New York, iron ore, the main export of Australia, rose to $118 a tonne.");
    assert_eq!(named(&at, &other).await, "AU 2 in 2, US 1 in 1");
    for (text, why) in [
        (after, "BARE_FIRST"),
        (in_words, "BARE_FIRST"),
        (once, "PLACES"),
        (together, "PLACES"),
        (seldom, "PLACES"),
        (other, "OTHER_COUNTRY US"),
    ] {
        assert_eq!(row(&at, &text, "$118").await, "$118 undecided DEFAULT 0", "{text:?}");
        assert_eq!(reason(&at, &text, "$118").await, why, "{text:?}");
        // The field says USD all the same, and the program does not take it.
        let answer = answer(&at, &text).await;
        let amounts = money::amounts(&answer, "").unwrap();
        let (_, _, open) = amounts.iter().find(|(_, _, m)| m.currency_source() == CurrencySource::Default).unwrap();
        assert_eq!((open.currency.as_str(), money::currency_of(open)), ("USD", None));
    }
    says("If one of them isn't true, the amount is **undecided**. That doesn't mean US dollars.");
    says(
        "An undecided `$` amount has `USD` in its field `currency` too, because that is how the server reads the sign alone.",
    );
    server.stop().await;
}

#[tokio::test]
async fn the_sources_and_their_confidences_are_the_servers() {
    let (server, at) = served(Some(RATES)).await;
    let page = lesson();
    let its = page.split_once("| Source | Confidence |").unwrap().1.lines().skip(2);
    let (mut shown, mut words): (Vec<String>, Vec<&str>) = Default::default();
    for line in its.take_while(|line| line.starts_with('|')) {
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        shown.push(format!("{} {}", cells[0].trim_matches('`'), cells[1]));
        words.push(cells[2]);
    }
    let agency = with(&blocks()[5], "home-country", "US");
    let mut found = Vec::new();
    for (given, words) in [(&blocks()[1], "A$50,000"), (&agency, "$118"), (&blocks()[1], "$5"), (&blocks()[3], "$5")] {
        let rows = table(&at, given).await;
        let cells = rows.iter().find(|cells| cells[0] == words).unwrap();
        found.push(cells[cells.len() - 2..].join(" "));
    }
    assert_eq!(shown, found);
    assert_eq!(shown, ["WRITTEN 1", "GIVEN 0.9", "DOCUMENT 0.8", "DEFAULT 0"]);
    // What the four runs were: an amount with an A, a home country in the request, neither of the two, and nothing at all.
    let meaning = [
        "the amount itself, as in `A$50,000`",
        "a home country that you send with the text",
        "the rest of the text, by the three rules",
        "nothing: the amount is undecided",
    ];
    assert_eq!(words, meaning);
    says(
        "The confidence only puts the sources in order. Nobody measured it, so 0.8 doesn't mean that eight out of ten such amounts are right.",
    );
    assert!(flat(&read("docs/money.md")).contains("not measured: 0.8 is no chance of 8 in 10"));
    server.stop().await;
}

/// The other two sources are guesses, and decide only for a request that asks for them. The vote can be for US dollars too.
#[tokio::test]
async fn the_two_guesses_have_to_be_asked_for() {
    let (server, at) = served(None).await;
    let places = "Shops in Perth, Sydney, Melbourne, Brisbane and Adelaide sell a flat white for $5. \
         Australian drinkers pay it. Australia has many cafes.";
    let texas = "The Texas grocer Orex raised prices in Dallas. Bread is $4.50. It has 40 shops in Texas and in Ohio.";
    let guesses = [
        ("SYDNEY, Jan 27 - A flat white costs $5 now.", CurrencySource::Dateline, "AUD"),
        (places, CurrencySource::Vote, "AUD"),
        (texas, CurrencySource::Vote, "USD"),
    ];
    for (text, guess, dollar) in guesses {
        let mut request = money::request(text, &Settings::of(&[("step", money::STEPS[1])])).unwrap();
        for (least, want) in [(CurrencySource::Unspecified, CurrencySource::Default), (guess, guess)] {
            request.money_currency = Some(MoneyCurrency { least_source: least as i32, ..Default::default() });
            let answer = analyzed(&at, request.clone()).await.unwrap();
            let amounts = money::amounts(&answer, "").unwrap();
            assert_eq!(amounts[0].2.currency_source(), want, "{text}");
            assert_eq!(money::currency_of(amounts[0].2), (want == guess).then_some(dollar), "{text}");
        }
        // The schema lists the sources from the strongest to the weakest.
        assert!(guess as i32 > CurrencySource::Document as i32);
    }
    says(
        "Two weaker sources, `DATELINE` and `VOTE`, are guesses. The server makes them only when a request asks for them.",
    );
    says("In `money_currency` you can ask for the two guesses with it.");
    server.stop().await;
}

#[tokio::test]
async fn the_program_refuses_what_it_cannot_do() {
    // No server is at this address, and none is asked.
    let nowhere = "http://127.0.0.1:9";
    let of = |pairs: &[(&str, &str)]| -> Given { pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect() };
    for (given, want) in [
        (of(&[("text", "$5"), ("home", "AU")]), "--home is not a setting of this block"),
        (of(&[("text", "$5"), ("step", "turbo-numeric:numbers")]), "--step `turbo-numeric:numbers` is not one of"),
        (of(&[]), "--text"),
    ] {
        let why = money::run(&settings(nowhere, &given)).await.unwrap_err().to_string();
        assert!(why.contains(want), "{why}");
    }
    let (server, at) = served(Some(RATES)).await;
    assert_eq!(printed(&at, &of(&[("text", "A flat white in Adelaide.")])).await, "no amount of money found\n");
    // What the server refuses is said in its words.
    let wrong = with(&blocks()[3], "home-country", "UK");
    let why = money::run(&settings(&at, &wrong)).await.unwrap_err().to_string();
    assert!(why.contains("the code of the United Kingdom is GB"), "{why}");
    server.stop().await;
}
