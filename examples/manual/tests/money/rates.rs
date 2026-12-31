//! The second half of the lesson, held to the server: the rates of a day,
//! where that day comes from, a day that has none, the four counts of a
//! conversion, what a request can ask for, and the start of a server with
//! rates. The currencies are in `tests/money.rs`, with what both share.

use turbo_kserve::config::Args;
use turbo_numeric::Date;
use turbo_numeric::money::MAX_STALENESS_DAYS;

use super::*;

/// The day of the week of `date`, 0 for a Sunday. The days are counted from 1 January 1970, a Thursday.
fn weekday(date: Date) -> i64 {
    (date.epoch_day() + 4).rem_euclid(7)
}

fn file_has_no_weekend() -> bool {
    EcbRates::parse(&read(RATES)).unwrap().dates().all(|date| ![0, 6].contains(&weekday(date)))
}

/// A text of my own through the step that converts, into US dollars.
fn converting(text: &str) -> Given {
    [("text", text), ("step", money::STEPS[2]), ("target-currency", "USD")].map(|(k, v)| (k.into(), v.into())).to_vec()
}

/// The day of the rate that each converted amount has.
async fn rate_days(at: &str, given: &Given) -> Vec<String> {
    let answer = answer(at, given).await;
    money::amounts(&answer, "converted").unwrap().iter().map(|(_, _, money)| money.rate_date().to_owned()).collect()
}

#[tokio::test]
async fn the_report_is_converted_at_the_rate_of_its_day() {
    let (server, at) = served(Some(RATES)).await;
    let report = &blocks()[2];
    let out = printed(&at, report).await;
    let end = "The text names AU 6 times in 4 sentences.\n\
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
    says(
        "publishes **reference rates** every working day: what one euro is worth in dollars, yen, won and other currencies.",
    );
    assert!(file_has_no_weekend(), "a rate of a Saturday or a Sunday");
    says("They are for information,");
    assert!(flat(&read("docs/licences.md")).contains("The rates are published for information only"));
    // The two rates of the ECB, and what they make.
    let file = read(RATES);
    let heads: Vec<&str> = file.lines().next().unwrap().split(',').collect();
    let quote = |day: &str, currency: &str| -> f64 {
        let cells: Vec<&str> = file.lines().find(|line| line.starts_with(day)).unwrap().split(',').collect();
        cells[heads.iter().position(|head| *head == currency).unwrap()].parse().unwrap()
    };
    let (usd, aud) = (quote("2011-01-27", "USD"), quote("2011-01-27", "AUD"));
    says(&format!(
        "One euro was {usd} US dollars, and it was {aud} Australian dollars. Divide the first by the second,"
    ));
    says(&format!("and you have what one Australian dollar was worth: {:.4} US dollars", usd / aud));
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
    says("On 27 January 2011 the two dollars were worth nearly the same");
    let later = with(report, "publication-date", DAY);
    assert_eq!(table(&at, &later).await[1][2], "32582.87");
    assert!(printed(&at, &later).await.contains("The date is 2026-12-24, from the request."));
    says("type `2026-12-24` as the date of publication and run it again.");
    says("At the rate of that day the same `A$50,000` comes to 32,582.87 US dollars.");
    // The sum that the reader is asked to check.
    let euros = table(&at, &with(report, "target-currency", "EUR")).await;
    assert_eq!(euros[1][2], format!("{:.2}", 50_000.0 / aud));
    says(&format!("check `A$50,000` by hand. The ECB's rate on that day was {aud} Australian dollars for one euro."));
    server.stop().await;
}

/// Without a date of publication it is the first full date in the text, whatever day that is.
#[tokio::test]
async fn the_first_full_date_in_a_text_can_be_the_wrong_one() {
    let (server, at) = served(Some(RATES)).await;
    let begins = "The floods of 27 January 2011 are history";
    for then in ["Milk now costs A$3.10.", "On 24 December 2026 milk was A$3.10."] {
        let old = converting(&format!("{begins}. {then}"));
        assert_eq!(row(&at, &old, "A$3.10").await, "A$3.10 AUD 3.07 WRITTEN 1", "{then}");
        assert!(printed(&at, &old).await.contains("The date is 2011-01-27, from the text."), "{then}");
        let known = with(&old, "publication-date", DAY);
        assert_eq!(row(&at, &known, "A$3.10").await, "A$3.10 AUD 2.02 WRITTEN 1", "{then}");
    }
    says("The day on which the text was published. If you send that date along, as you just did, the server uses it.");
    says("Otherwise it takes the first full date in the text. That works for a report that starts with its own date.");
    says(&format!(
        "But a text that begins with *{begins}* gets the rates of 2011, even if it was written yesterday. So send the date of publication whenever you know it."
    ));
    // With no date at all nothing is converted, and not at the rate of today either.
    let undated = printed(&at, &converting("Milk now costs A$3.10.")).await;
    assert!(undated.ends_with("There is no date.\nconverted 0, left out 0, without a date 1, without a rate 0\n"));
    says("If there is no date at all, the server converts nothing. It never takes today's rate,");
    server.stop().await;
}

/// On a weekend and a holiday it is the last rate before the day, and one more than seven days old is none.
#[tokio::test]
async fn a_day_without_a_rate_takes_the_last_one_before_it() {
    let (server, at) = served(Some(RATES)).await;
    let report = &blocks()[2];
    let file = read(RATES);
    assert!(file.lines().nth(1).unwrap().starts_with(&format!("{DAY},")), "the last day of the file is {DAY}");
    let of = table(&at, &with(report, "publication-date", DAY)).await;
    for day in ["2026-12-26", "2026-12-31"] {
        let later = with(report, "publication-date", day);
        assert_eq!(rate_days(&at, &later).await, [DAY; 9], "{day}");
        assert_eq!(table(&at, &later).await, of, "{day}");
        assert!(printed(&at, &later).await.contains(&format!("(rate of {DAY})")));
    }
    assert_eq!(weekday(Date::new(2026, 12, 26).unwrap()), 6, "a Saturday");
    says("The ECB publishes no rates on weekends or on a few holidays.");
    says("So 26 December 2026, the Saturday after Christmas Day, gets the rate of 24 December.");
    // The last of the seven days is 31 December, and the next one has no rate.
    assert_eq!(MAX_STALENESS_DAYS, 7);
    says("the server takes the last rate before it, up to seven days back.");
    let late = with(report, "publication-date", "2027-01-01");
    let end = "converted 0, left out 0, without a date 0, without a rate 9\n";
    assert!(printed(&at, &late).await.ends_with(end));
    says("If there is none in those seven days either, the amount is not converted.");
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
    says("The four counts in the last line add up to the number of amounts.");
    // What each of three means: the coffee as it is, with its currency and no date, and with a day that the file does not have.
    for (given, want) in [
        (&blocks[3], "converted 0, left out 1, without a date 0, without a rate 0"),
        (&home, "converted 0, left out 0, without a date 1, without a rate 0"),
        (&old, "converted 0, left out 0, without a date 0, without a rate 1"),
    ] {
        assert_eq!(printed(&at, given).await.lines().last(), Some(want));
    }
    says(
        "*Left out* counts undecided amounts and those below the evidence level you chose. The other two counts are for amounts that meet it:",
    );
    says("*without a date* when neither the request nor the text has one,");
    says("and *without a rate* when the file has no rate for them on that day or in the seven days before it.");
    server.stop().await;
}

/// The server converts an undecided amount for a request that asks for it, and none of the lesson does.
#[tokio::test]
async fn an_undecided_amount_is_converted_only_when_a_request_asks_for_it() {
    let (server, at) = served(Some(RATES)).await;
    for (text, sign, want) in [("A flat white for $5.", "USD", "4.68"), ("A flat white for £5.", "GBP", "5.97")] {
        let given = with(&with(&converting(text), "target-currency", "EUR"), "publication-date", DAY);
        let mut request = money::request(text, &settings(&at, &given)).unwrap();
        assert_eq!((request.money_conversion.as_ref().unwrap().least_source, &request.money_currency), (0, &None));
        let plain = analyzed(&at, request.clone()).await.unwrap();
        assert!(money::amounts(&plain, "converted").unwrap().is_empty(), "{text}");
        request.money_conversion.as_mut().unwrap().least_source = CurrencySource::Default as i32;
        let asked = analyzed(&at, request).await.unwrap();
        let amounts = money::amounts(&asked, "converted").unwrap();
        let (_, _, five) = amounts[0];
        assert_eq!((five.source_currency(), five.plain_amount.as_str()), (sign, want), "{text}");
        assert_eq!(five.currency_source(), CurrencySource::Default, "it is undecided all the same");
    }
    says("So `$5` stays undecided, and the server doesn't convert it.");
    says("In `money_conversion` you can have undecided amounts converted all the same, by their sign alone.");
    says("The lesson skips that fallback.");
    server.stop().await;
}

/// The names that the lesson gives of fields are those of the request and of the answer.
#[test]
fn the_fields_that_the_lesson_names_are_in_the_schema() {
    let schema = ["analysis", "typed_annotations"].map(|part| read(&format!("server/proto/turbo_{part}.proto")));
    let schema = schema.concat();
    for (message, field) in [
        ("AnalyzePipelineRequest", "repeated string steps = "),
        ("AnalyzePipelineRequest", "optional MoneyCurrency money_currency = "),
        ("AnalyzePipelineRequest", "optional MoneyConversion money_conversion = "),
        ("MoneyCurrency", "string home_country = "),
        ("MoneyCurrency", "CurrencySource least_source = "),
        ("MoneyConversion", "string target_currency = "),
        ("MoneyConversion", "string publication_date = "),
        ("MoneyConversion", "CurrencySource least_source = "),
        ("MoneyAnnotation", "string currency = "),
        ("MoneyAnnotation", "CurrencyUndecided undecided = "),
    ] {
        let its = schema.split_once(&format!("\nmessage {message}\n{{")).expect(message).1;
        assert!(its.split_once("\n}").unwrap().0.contains(field), "{message} has no {field}");
    }
    says("The step is a name in `steps`, the home country is `money_currency.home_country`,");
    says("and the date and the currency to convert into are in `money_conversion`.");
    says("Both also have a field `least_source`, the weakest source that counts.");
    says("has `USD` in its field `currency` too");
    says("why an amount is undecided, in the field `undecided`.");
}

/// The arguments and position of server command n, counting from zero.
fn start(page: &str, n: usize) -> (usize, String) {
    let (at, prefix) =
        page.match_indices("```sh\ncargo run --release -p turbo-kserve -- ").nth(n).expect("a server's start");
    (at, page[at + prefix.len()..].split("```").next().unwrap().to_owned())
}

/// The steps that find the money run without rates. The one that converts says how to get them.
#[tokio::test]
async fn a_server_without_rates_says_so() {
    let (server, at) = served(None).await;
    let why = money::run(&settings(&at, &blocks()[2])).await.unwrap_err().to_string();
    assert_eq!(why, "the server has no exchange rates: start it with --exchange-rates and a file of rates");
    // The lesson starts a server with its rates before the first conversion.
    assert!(start(&lesson(), 1).0 < lesson().find("step: turbo-numeric:converted-money").unwrap());
    says("There is a small one for this lesson, with six days and nine currencies");
    says("The file of this lesson has only six days.");
    let file = read(RATES);
    assert_eq!((file.lines().count() - 1, file.lines().next().unwrap().split(',').count() - 1), (6, 9));
    server.stop().await;
}

/// Both startup paths keep the first lesson's models and add the same file of rates.
#[test]
fn both_commands_start_a_server_with_rates() {
    let first = read("manual/start/first-call.md");
    let (quick, preset) = (start(&lesson(), 0).1, start(&first, 0).1);
    assert_eq!(preset, "--learn\n");
    assert_eq!(quick, format!("{} --exchange-rates {RATES}\n", preset.trim_end()));
    let args = Args::parse_with(quick.split_whitespace().map(str::to_owned), |_| None).unwrap();
    assert_eq!(args.models.len(), 2);
    assert_eq!(args.exchange_rates, Some(RATES.into()));
    let (command, before) = (start(&lesson(), 1).1, start(&first, 1).1);
    assert_eq!(command, format!("{} \\\n    --exchange-rates {RATES}\n", before.trim_end()));
    says("If you made the model folder in \"Your first call\", use the command for that bundle with one more line:");
    assert!(before.ends_with("--workbench-listen 127.0.0.1:8080\n"), "{before}");
    says("open `http://127.0.0.1:8080/learn/values/currencies`");
    // The server reads it, and refuses it without the model.
    let words = |command: &str| -> Vec<String> {
        command.split_whitespace().filter(|word| *word != "\\").map(str::to_owned).collect()
    };
    let args = Args::parse_with(words(&command), |_| None).unwrap();
    let bundles: Vec<&str> = args.models.iter().map(|model| model.bundle.as_str()).collect();
    assert_eq!((bundles, args.exchange_rates), (vec!["bundles/potion-base-8M"], Some(RATES.into())));
    let mut without = words(&command);
    let model = without.iter().position(|word| word == "--model").unwrap();
    without.drain(model..model + 2);
    assert_eq!(Args::parse_with(without, |_| None).unwrap_err(), "at least one --model is required");
    says("This lesson needs no model. The second half needs a file with exchange rates");
    let make = "cargo run --release -p turbo-bundle -- make minishlab/potion-base-8M upstream/potion-base-8M bundles/potion-base-8M";
    assert!(words(&first).join(" ").contains(make));
    says("if your server isn't running yet, start it with [one of the commands further down](#the-rate-of-the-day).");
    // The whole file of the ECB goes to the same flag.
    says("start the server with `--exchange-rates eurofxref-hist.csv`");
    assert!(read("docs/grpc-analysis.md").contains("--exchange-rates eurofxref-hist.csv"));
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
async fn a_stricter_conversion_keeps_the_evidence_and_counts_the_omissions() {
    let (server, at) = served(Some(RATES)).await;
    let strict = |given: &Given, rule| with(given, "convert-from", rule);
    let report = strict(&blocks()[2], "written");
    assert_eq!(row(&at, &report, "$5").await, "$5 AUD not converted DOCUMENT 0.8");
    assert!(printed(&at, &report).await.contains("converted 1, left out 8, without a date 0, without a rate 0"));
    let wire = with(&blocks()[5], "home-country", "US");
    assert_eq!(row(&at, &strict(&wire, "written"), "$118").await, "$118 USD not converted GIVEN 0.9");
    assert_eq!(row(&at, &strict(&wire, "given"), "$118").await, "$118 USD 118.00 GIVEN 0.9");
    assert_eq!(row(&at, &strict(&wire, "given"), "A$14.20").await, "A$14.20 AUD 9.25 WRITTEN 1");
    assert!(money::request("test", &settings(&at, &strict(&wire, "default"))).is_err());
    server.stop().await;
}
