//! The `money` example, run against a real server in this process (it must
//! serve a model to start; the steps that find money read none): the
//! lesson's printout, the amounts of its report by the sign and by what the
//! rest of the text says, the rates of the day, and each text that stays
//! undecided or comes out wrong. What the lesson says of the project's own
//! test is held to docs/money.md, and its file of rates to docs/licences.md.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{CurrencySource, TypedDocumentResult};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::pii::{analyzed, layer};
use turbo_manual_examples::{Settings, samples};
use turbo_numeric::EcbRates;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/money.rs"]
mod money;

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

/// The settings of a block with a `text`, without `words` in it, as the lesson tells the reader to change it.
fn without(given: &Given, words: &str) -> Given {
    let text = &given.iter().find(|(key, _)| key == "text").unwrap().1;
    assert_eq!(text.matches(words).count(), 1, "{words}");
    says(&format!("`{words}`"));
    with(given, "text", &text.replace(words, ""))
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

/// The names of the text that count for `country`, in their order.
async fn names(at: &str, given: &Given, country: &str) -> Vec<String> {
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
            names.push(text[a.spans[0].start as usize..a.spans[0].end as usize].to_owned());
        }
    }
    names
}

/// How many places of the text name each country for sure, as `CA 2, US 1`.
async fn named(at: &str, given: &Given) -> String {
    let answer = answer(at, given).await;
    let evidence = money::evidence(&answer).unwrap();
    let mut named: Vec<_> = evidence.names.iter().map(|n| (n.sure, n.country_code.clone())).collect();
    named.sort_by(|a, b| b.cmp(a));
    named.iter().map(|(sure, country)| format!("{country} {sure}")).collect::<Vec<_>>().join(", ")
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
    says("caption: Nine amounts of money in a news report from Australia, eight of them read as US dollars");
    says("The other eight have a **bare** `$`, one with no letter in front");
    says("reads every bare `$` as US dollars");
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
    assert_eq!(named(&at, report).await, "AU 6");
    says("That makes six places for Australia, and the text names no other country.");
    let found = names(&at, report, "AU").await;
    let counts = |words: &str| words.split(", ").map(|word| found.iter().filter(|n| *n == word).count()).sum::<usize>();
    let page = lesson();
    let its = page.split_once("| As written |").unwrap().1.lines().skip(2).take_while(|line| line.starts_with('|'));
    let mut sum = 0;
    for line in its {
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        assert_eq!(cells[2], counts(cells[0]).to_string(), "{line}");
        sum += counts(cells[0]);
    }
    assert_eq!((sum, found.len()), (6, 6), "{found:?}");
    says(
        "the Prime Minister of Australia, the floods in Queensland. And the report says it once itself, with `A$50,000`",
    );
    let text = flat(&read("demo/static/samples/texts/flood_levy.txt"));
    assert!(text.contains("The Prime Minister of Australia") && text.contains("Queensland floods"), "{text}");
    assert_eq!(text.matches("A$").count(), 1);
    says("caption: The report names Australia in six places and writes A$50,000 once, so the other eight amounts turn");
    server.stop().await;
}

#[tokio::test]
async fn a_bare_dollar_needs_all_three_things() {
    let (server, at) = served(None).await;
    let of = |text: &str| vec![("text".into(), text.into()), ("step".into(), money::STEPS[1].into())];
    // Where a country is named more than once here, each name has a sentence of its own.
    let decided = of("Shares of Australian miner Orex rose 2 percent to A$14.20. \
         Iron ore, the main export of Australia, rose to $118 a tonne.");
    assert_eq!(row(&at, &decided, "$118").await, "$118 AUD DOCUMENT 0.8");
    says("A bare `$` gets the currency of another amount only when three things are true:");
    says("1. The first amount with a `$` says its currency, as `A$50,000` does.");
    let after = of("Iron ore, the main export of Australia, rose to $118 a tonne. \
         Shares of Australian miner Orex rose 2 percent to A$14.20.");
    says("2. The text names the country of that currency more than once, and more often than any other country.");
    let once = of("Shares of Australian miner Orex rose 2 percent to A$14.20. Iron ore rose to $118 a tonne.");
    assert_eq!(named(&at, &once).await, "AU 1");
    let seldom = of("Shares of Australian miner Orex rose 2 percent to A$14.20. Australia sells its iron to Germany. \
         Mills in Berlin want more of it. One in Munich has closed. Iron ore rose to $118 a tonne.");
    assert_eq!(named(&at, &seldom).await, "DE 3, AU 2");
    says("3. Nothing in the text points to another country with a dollar of its own.");
    let other = of("Shares of Australian miner Orex rose 2 percent to A$14.20. \
         In New York, iron ore, the main export of Australia, rose to $118 a tonne.");
    assert_eq!(named(&at, &other).await, "AU 2, US 1");
    for (text, why) in [(after, "BARE_FIRST"), (once, "PLACES"), (seldom, "PLACES"), (other, "OTHER_COUNTRY US")] {
        assert_eq!(row(&at, &text, "$118").await, "$118 undecided DEFAULT 0", "{text:?}");
        assert_eq!(reason(&at, &text, "$118").await, why, "{text:?}");
        // The field says USD all the same, and the program does not take it.
        let answer = answer(&at, &text).await;
        let amounts = money::amounts(&answer, "").unwrap();
        let (_, _, open) = amounts.iter().find(|(_, _, m)| m.currency_source() == CurrencySource::Default).unwrap();
        assert_eq!((open.currency.as_str(), money::currency_of(open)), ("USD", None));
    }
    says("If one of them isn't true, the amount is **undecided**. That doesn't mean US dollars.");
    says("Even an undecided amount has `USD` in its field `currency`");
    server.stop().await;
}

#[tokio::test]
async fn each_of_the_short_texts_has_a_reason_of_its_own() {
    let (server, at) = served(Some(RATES)).await;
    let short = &blocks()[3..];
    let reasons = [
        ("$5", "NONE_WRITTEN", "The line below the table has the reason as the answer names it, `NONE_WRITTEN`."),
        ("$3.20", "OTHER_COUNTRY US", "So `$3.20` stays undecided, and the reason is `OTHER_COUNTRY`."),
        ("$118", "AGENCY", "`$118` stays undecided, and the reason is `AGENCY`."),
    ];
    assert_eq!(short.len(), reasons.len());
    for (given, (words, why, sentence)) in short.iter().zip(reasons) {
        assert_eq!(reason(&at, given, words).await, why);
        says(sentence);
    }
    says("The answer also says why an amount is undecided, in the field `undecided`.");
    says("The three short texts further down each have a different reason.");
    let docs = read("docs/money.md");
    let table = docs.split_once("| Reason | What is so |").unwrap().1;
    assert_eq!(table.lines().skip(2).take_while(|line| line.starts_with('|')).count(), 12);
    says("has the whole rule with its exceptions and all twelve reasons");
    server.stop().await;
}

#[tokio::test]
async fn the_sources_and_their_confidences_are_the_servers() {
    let (server, at) = served(Some(RATES)).await;
    let page = lesson();
    let its = page.split_once("| Source | Confidence |").unwrap().1.lines().skip(2);
    let mut shown: Vec<String> = Vec::new();
    for line in its.take_while(|line| line.starts_with('|')) {
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(|cell| cell.trim().trim_matches('`')).collect();
        shown.push(format!("{} {}", cells[0], cells[1]));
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
    says("| the amount itself, as in `A$50,000` |");
    says(
        "The confidence only puts the four in order. Nobody measured it, so 0.8 doesn't mean that eight out of ten such amounts are right.",
    );
    assert!(flat(&read("docs/money.md")).contains("not measured: 0.8 is no chance of 8 in 10"));
    server.stop().await;
}

#[tokio::test]
async fn the_report_is_converted_at_the_rate_of_its_day() {
    let (server, at) = served(Some(RATES)).await;
    let report = &blocks()[2];
    let out = printed(&at, report).await;
    let end = "The text names AU in 6 places.\n\
         The date is 2011-01-27, from the text. 1 AUD = 0.9906825568797400 USD\n\
         converted 9, left out 0, without a date 0, without a rate 0\n";
    assert!(out.ends_with(end), "{out}");
    let column = |rows: Vec<Vec<String>>| rows[1..].iter().map(|cells| cells[2].clone()).collect::<Vec<_>>().join(" ");
    let dollars = "49534.13 49534.13 49534.13 99068.26 99068.26 59440.95 0.99 99068.26 4.95";
    assert_eq!(column(table(&at, report).await), dollars);
    says("The report starts with its date, January 27, 2011, and the server takes the rates of that day.");
    let text = read("demo/static/samples/texts/flood_levy.txt");
    assert_eq!(text.lines().next(), Some("Thursday, January 27, 2011"));
    says("What is `A$50,000` in US dollars, or in Korean won? That depends on the day.");
    // The two rates of the ECB, and what they make.
    let file = read(RATES);
    let heads: Vec<&str> = file.lines().next().unwrap().split(',').collect();
    let quote = |day: &str, currency: &str| -> f64 {
        let cells: Vec<&str> = file.lines().find(|line| line.starts_with(day)).unwrap().split(',').collect();
        cells[heads.iter().position(|head| *head == currency).unwrap()].parse().unwrap()
    };
    let (usd, aud) = (quote("2011-01-27", "USD"), quote("2011-01-27", "AUD"));
    says(&format!("One euro was {usd} US dollars, and it was {aud} Australian dollars."));
    says(&format!("what one Australian dollar was worth: {:.4} US dollars", usd / aud));
    says("caption: The nine amounts in US dollars at the rate of 27 January 2011,");
    says(&format!("when one Australian dollar was worth {:.4} US dollars.", usd / aud));
    assert_eq!(format!("{:.2}", 50_000.0 * usd / aud), "49534.13");
    says("The server keeps 16 digits of that, and `A$50,000` comes to 49,534.13 US dollars.");
    assert_eq!("0.9906825568797400".trim_start_matches("0.").len(), 16);
    // Another currency, and another day.
    let won = table(&at, &with(report, "target-currency", "KRW")).await;
    assert_eq!((won[0][2].as_str(), won[1][2].as_str()), ("in KRW", "55087396"));
    says("Now it is 55,087,396 won.");
    assert!((1.0 - usd / aud).abs() < 0.01);
    says("In 2011 the two dollars were worth nearly the same");
    let later = with(report, "publication-date", DAY);
    assert_eq!(table(&at, &later).await[1][2], "32582.87");
    assert!(printed(&at, &later).await.contains("The date is 2026-12-24, from the request."));
    says(
        "type `2026-12-24` as the date of publication. On that day the same `A$50,000` was worth 32,582.87 US dollars.",
    );
    // The sum that the reader is asked to check.
    let euros = table(&at, &with(report, "target-currency", "EUR")).await;
    assert_eq!(euros[1][2], format!("{:.2}", 50_000.0 / aud));
    says(&format!("check `A$50,000` by hand. The ECB's rate on that day was {aud} Australian dollars for one euro."));
    server.stop().await;
}

#[tokio::test]
async fn a_text_that_does_not_say_stays_undecided() {
    let (server, at) = served(Some(RATES)).await;
    let cafe = &blocks()[3];
    assert_eq!(named(&at, cafe).await, "AU 1");
    assert_eq!(row(&at, cafe, "$5").await, "$5 undecided not converted DEFAULT 0");
    says("So `$5` stays undecided, and an undecided amount is never converted.");
    let end = |line: &str| format!("There is no date.\n{line}\n");
    let out = printed(&at, cafe).await;
    assert!(out.ends_with(&end("converted 0, left out 1, without a date 0, without a rate 0")), "{out}");
    // An undecided amount stays out with a date too.
    let dated = with(cafe, "publication-date", DAY);
    assert_eq!(row(&at, &dated, "$5").await, "$5 undecided not converted DEFAULT 0");
    // The home country decides it, and without a date it is not converted.
    let home = with(cafe, "home-country", "AU");
    assert_eq!(row(&at, &home, "$5").await, "$5 AUD not converted GIVEN 0.9");
    let out = printed(&at, &home).await;
    assert!(out.ends_with(&end("converted 0, left out 0, without a date 1, without a rate 0")), "{out}");
    says("Now `$5` is in Australian dollars. It still isn't converted.");
    says("the counts under the table say so: *without a date 1*");
    says("If there is no date at all, it converts nothing.");
    let both = with(&home, "publication-date", DAY);
    assert_eq!(row(&at, &both, "$5").await, "$5 AUD 3.26 GIVEN 0.9");
    says("Type `2026-12-24` as the date of publication, and `$5` comes to 3.26 US dollars.");
    server.stop().await;
}

#[tokio::test]
async fn two_countries_leave_it_open_and_a_foreign_one_in_two_sentences_is_taken_for_its_own() {
    let (server, at) = served(Some(RATES)).await;
    let two = &blocks()[4];
    assert_eq!(two, &with(two, "publication-date", DAY));
    assert_eq!(named(&at, two).await, "CA 2, US 1");
    assert_eq!(names(&at, two, "CA").await, ["Toronto", "Canadian"]);
    assert_eq!(names(&at, two, "US").await, ["New York"]);
    says(
        "`C$142.10` says that it's in Canadian dollars, and two sentences name Canada, the first with *Toronto* and the second with *Canadian*. But *New York* points to the United States",
    );
    says("caption: A text that names Canada in two sentences and the United States in a third, with a price");
    let text = &two.iter().find(|(key, _)| key == "text").unwrap().1;
    let sentences: Vec<&str> = text.split_inclusive(". ").collect();
    assert_eq!(sentences.len(), 3);
    for (sentence, name) in sentences.iter().zip(["Toronto", "Canadian", "New York"]) {
        assert!(sentence.contains(name), "{sentence}");
    }
    assert_eq!(row(&at, two, "C$142.10").await, "C$142.10 CAD 98.93 WRITTEN 1");
    assert_eq!(row(&at, two, "$3.20").await, "$3.20 undecided not converted DEFAULT 0");
    let one = without(two, "In New York, ");
    assert_eq!(named(&at, &one).await, "CA 2");
    assert_eq!(row(&at, &one, "$3.20").await, "$3.20 CAD 2.23 DOCUMENT 0.8");
    says(
        "and `$3.20` turns into Canadian dollars. A short text that names a foreign country in two sentences, and no \
          other country at all, has no protection against this mistake.",
    );
    server.stop().await;
}

#[tokio::test]
async fn a_dateline_with_an_agency_leaves_the_bare_dollar_open() {
    let (server, at) = served(Some(RATES)).await;
    let story = &blocks()[5];
    let its = "A$14.20 AUD 9.25 WRITTEN 1";
    assert_eq!(row(&at, story, "A$14.20").await, its);
    assert_eq!(row(&at, story, "$118").await, "$118 undecided not converted DEFAULT 0");
    let agency = "The text names AU in 2 places. It says that it comes from an international news agency.\n";
    assert!(printed(&at, story).await.contains(agency));
    says("In the report, the A in `A$50,000` told you that the other dollars are Australian too.");
    says("When the dateline names such an agency, the server doesn't take the currency of `A$14.20` for the rest.");
    // The five agencies, and one that writes for Australian papers.
    says("The server knows five of them: AFP, AP, Bloomberg, Dow Jones and Reuters.");
    let text = &story.iter().find(|(key, _)| key == "text").unwrap().1;
    for (agency, want) in
        ["AFP", "AP", "Bloomberg", "Dow Jones", "Reuters"].map(|a| (a, "undecided")).into_iter().chain([("AAP", "AUD")])
    {
        let given = with(story, "text", &text.replace("Reuters", agency));
        assert_eq!(row(&at, &given, "$118").await.split(' ').nth(1), Some(want), "{agency}");
    }
    let local = without(story, "(Reuters) ");
    assert_eq!(row(&at, &local, "$118").await, "$118 AUD 76.90 DOCUMENT 0.8");
    says("Nothing in the text shows any more that it comes from an agency.");
    says("and `$118` turns into Australian dollars. That is wrong.");
    for given in [story, &local] {
        let home = with(given, "home-country", "US");
        assert_eq!(row(&at, &home, "$118").await, "$118 USD 118.00 GIVEN 0.9");
        assert_eq!(row(&at, &home, "A$14.20").await, its);
    }
    says(
        "run the text once more, with the agency or without: `$118` is in US dollars, and `A$14.20` still says for itself that it isn't",
    );
    server.stop().await;
}

#[tokio::test]
async fn the_four_counts_add_up_to_the_number_of_amounts() {
    let (server, at) = served(Some(RATES)).await;
    let blocks = blocks();
    let home = with(&blocks[3], "home-country", "AU");
    let old = with(&home, "publication-date", "1990-12-24");
    let mut seen = [0; 4];
    for given in blocks[2..].iter().chain([&home, &old]) {
        let out = printed(&at, given).await;
        let amounts = out.lines().take_while(|line| !line.is_empty()).count() - 1;
        let counts = out.lines().last().unwrap().split(", ").map(|part| part.rsplit(' ').next().unwrap());
        let counts: Vec<usize> = counts.map(|count| count.parse().unwrap()).collect();
        assert_eq!((counts.len(), counts.iter().sum()), (4, amounts), "{out}");
        counts.iter().zip(&mut seen).for_each(|(count, seen)| *seen += count);
    }
    assert!(seen.iter().all(|count| *count > 0), "each of the four is seen: {seen:?}");
    says("The four counts in the last line add up to the number of amounts");
    server.stop().await;
}

/// The project's own test of the rule, which the lesson quotes, is in docs/money.md.
#[test]
fn how_often_it_is_wrong_is_what_the_documentation_measured() {
    let docs = flat(&read("docs/money.md"));
    assert!(docs.contains("a sentence with an Australian price went before each of 1,956 American texts"));
    assert!(docs.contains("two names, 317 of the texts came out with Australian amounts"));
    says("put a sentence with an Australian company and its price in front of 1,956 American texts. In 317 of them");
    for (row, sentence) in [
        ("| less than 500 characters | 282 | 160 |", "Of the 282 texts with less than 500 characters it was 160"),
        ("| 5,000 and more | 462 | 2 |", "and of the 462 with 5,000 or more it was 2"),
    ] {
        assert!(docs.contains(row), "docs/money.md no longer has {row}");
        says(sentence);
    }
}

/// The steps that find the money run without rates. The one that converts says how to get them.
#[tokio::test]
async fn a_server_without_rates_says_so() {
    let (server, at) = served(None).await;
    let why = money::run(&settings(&at, &blocks()[2])).await.unwrap_err().to_string();
    assert_eq!(why, "the server has no exchange rates: start it with --exchange-rates and a file of rates");
    // The lesson starts the server of the first lesson, with its rates, before the first conversion.
    let start = |page: &str| {
        let (before, command) =
            page.split_once("```sh\ncargo run --release -p turbo-kserve ").expect("a server's start");
        (before.len(), command.split("```").next().unwrap().to_owned())
    };
    let ((place, command), (_, first)) = (start(&lesson()), start(&read("manual/start/first-call.md")));
    assert_eq!(command, format!("{} \\\n    --exchange-rates {RATES}\n", first.trim_end()));
    says("Stop your server and start it again at the repository root, with one more line than before:");
    assert!(place < lesson().find("step: turbo-numeric:converted-money").unwrap());
    assert!(first.ends_with("--workbench-listen 127.0.0.1:8080\n"), "{first}");
    says("open `http://127.0.0.1:8080/learn/values/currencies`");
    says("There is a small one for this lesson, with six days and nine currencies");
    says("The file of this lesson has only six days.");
    let file = read(RATES);
    assert_eq!((file.lines().count() - 1, file.lines().next().unwrap().split(',').count() - 1), (6, 9));
    server.stop().await;
}

/// The file of rates is the one of the licence record.
#[test]
fn the_rates_have_their_record() {
    let file = std::fs::read(root().join(RATES)).unwrap();
    let hash = turbo_sha256::sha256(&file).to_hex();
    let record = flat(&read("docs/licences.md"));
    let want = format!("`{RATES}` ({} bytes, SHA-256 `{hash}`)", file.len());
    assert!(record.contains(&want), "docs/licences.md has to say: {want}");
    says("[rates of the ECB](https://www.ecb.europa.eu/");
    let all = "since 1999](https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip)";
    assert!(record.contains(&format!("[history {all}")));
    says(&format!("The ECB has [all of them {all}"));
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
