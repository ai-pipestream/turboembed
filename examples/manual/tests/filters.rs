//! The `filters` example, run against a real server in this process (it
//! must serve a model to start; the query reads none): the lesson's
//! printed block, the other queries the lesson asks the reader to send,
//! the spans of the money filter and the refusals.

use std::path::{Path, PathBuf};

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::query_structured_filter_proto::Payload;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/filters.rs"]
mod filters;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the tiny test model loaded, and its address. A server
/// starts with a model; the query reads none.
async fn served() -> (Server, String) {
    let listen = "127.0.0.1:0".parse().unwrap();
    let bundle = root().join("testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle.display()));
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

fn page() -> String {
    std::fs::read_to_string(root().join("manual/values/numbers-dates-money.md")).unwrap()
}

/// The lesson's `query` and `today` and the block the program prints for
/// them, read out of the lesson: the settings of its `turbo run filters`
/// block, and the `text` fence after the link to the program.
fn lesson() -> (String, String, String) {
    let page = page();
    let block = &page[page.find("```turbo run filters\n").expect("a filters block")..];
    let block = &block[..block[3..].find("```").expect("the end of the block") + 3];
    let setting = |key: &str| block.lines().find_map(|l| l.strip_prefix(key)).expect("the block's setting").to_owned();
    let after = &page[page.find("[filters program](../examples/filters.rs)").expect("the link to the program")..];
    let fence = &after[after.find("```text\n").expect("the printed block") + 8..];
    let printed = fence[..fence.find("```").expect("the end of the printed block")].to_owned();
    (setting("query: "), setting("today: "), printed)
}

/// The lesson says `sentence`, whatever its line breaks: a test that
/// holds a number it states quotes it, so a change of the text shows.
fn says(sentence: &str) -> String {
    let flat = page().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
    format!("the lesson says: {sentence}")
}

async fn printed(at: &str, pairs: &[(&str, &str)]) -> Result<String, String> {
    let mut all = vec![("server", at)];
    all.extend_from_slice(pairs);
    filters::run(&Settings::of(&all)).await.map_err(|why| why.to_string())
}

#[tokio::test]
async fn filters_prints_the_lessons_block_and_the_queries_it_asks_for() {
    let (server, at) = served().await;
    let (query, today, block) = lesson();
    let out = printed(&at, &[("query", &query), ("today", &today)]).await.unwrap();
    assert_eq!(out, block, "the lesson's block under `filters program` is the program's output");
    assert!(out.lines().all(|l| !l.ends_with(' ')), "no line ends with a space:\n{out}");

    // The money filter covers the word and the amount; its value the amount alone.
    let mut client = AnalysisServiceClient::connect(at.clone()).await.unwrap();
    let settings = Settings::of(&[("query", &query), ("today", &today)]);
    let answer = client.analyze_query(filters::request_of(&settings).unwrap()).await.unwrap().into_inner();
    let money = &answer.filters[0];
    let said = says("The filter covers the whole phrase, bytes 5 to 18. The amount alone is bytes 10 to 18.");
    assert_eq!(
        (money.span_start, money.span_end, money.value_span_start, money.value_span_end),
        (5, 18, 10, 18),
        "{said}"
    );
    let Some(Payload::Money(m)) = &money.payload else { panic!("{money:?}") };
    assert_eq!((m.currency.as_str(), m.decimal_text.as_str(), m.amount_f64), ("GBP", "10000", 10000.0));
    let day = &answer.filters[1];
    assert_eq!(day.layer_id, "turbo:temporal");
    let Some(Payload::Temporal(t)) = &day.payload else { panic!("{day:?}") };
    let said = says("It runs from -3061929600 until -3061843200, which is 86,400 seconds later.");
    assert_eq!(
        (t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms),
        (Some(-3061929600), Some(-3061843200), Some(86_400_000)),
        "{said}"
    );
    assert_eq!((t.origin.as_str(), t.grain.as_str()), ("RELATIVE", "day"));
    assert_eq!(answer.free_text, "bets end", "{}", says("The other words go into `free_text`: `bets end`."));

    // No day given as today: the money filter alone, the words given back.
    let said = says("Now only the money filter is left, and `free_text` is `bets end 80 days`.");
    for cleared in [vec![("query", query.as_str())], vec![("query", query.as_str()), ("today", "")]] {
        let out = printed(&at, &cleared).await.unwrap();
        assert_eq!(
            out,
            "1 filter. Free text: bets end 80 days\n\n \
             #  bytes  as written    comparison  kind   value      from  until\n \
             1  5..18  over £10,000  gt          money  10000 GBP\n",
            "{said}"
        );
    }
    let request = filters::request_of(&Settings::of(&[("query", "x"), ("today", "")])).unwrap();
    assert_eq!(request.reference_date_iso, "", "an empty box is left out of the request");

    // Two days named: the server counts the days between them.
    says("`arrivals between 2 October 1872 and 21 December 1872`. Both days are part of the range");
    let between = "arrivals between 2 October 1872 and 21 December 1872";
    let out = printed(&at, &[("query", between)]).await.unwrap();
    let said = says("The value is `(1872-10-02,1872-12-21,P80D)`");
    assert_eq!(
        out,
        "1 filter. Free text: arrivals\n\n \
         #  bytes  as written                                   comparison  kind       value                         from         until\n \
         1  9..52  between 2 October 1872 and 21 December 1872  range       daterange  (1872-10-02,1872-12-21,P80D)  -3068841600  -3061843200\n",
        "{said}"
    );
    let answer = client
        .analyze_query(filters::request_of(&Settings::of(&[("query", between)])).unwrap())
        .await
        .unwrap()
        .into_inner();
    let Some(Payload::Temporal(t)) = &answer.filters[0].payload else { panic!("{answer:?}") };
    let said = says("so the calendar shows 81 days.");
    assert_eq!(t.duration_ms, Some(81 * 86_400_000), "{said}");
    assert_eq!(t.end_epoch_seconds.unwrap() - t.start_epoch_seconds.unwrap(), 81 * 86_400, "{said}");

    // In Spanish: the same day.
    says("`regreso en 80 días`, which is Spanish for \"back in 80 days\".");
    let out = printed(&at, &[("query", "regreso en 80 días"), ("today", "1872-10-02")]).await.unwrap();
    assert_eq!(
        out,
        "1 filter. Free text: regreso\n\n \
         #  bytes  as written  comparison  kind  value       from         until\n \
         1  8..19  en 80 días  range       date  1872-12-21  -3061929600  -3061843200\n",
        "{}",
        says("With 1872-10-02 as **Today** you get the same day, 21 December.")
    );

    // A quantity, in metres too.
    let legs = Settings::of(&[("query", "legs under 1,310 mi")]);
    let answer = client.analyze_query(filters::request_of(&legs).unwrap()).await.unwrap().into_inner();
    let Some(Payload::Quantity(q)) = &answer.filters[0].payload else { panic!("{answer:?}") };
    let said = says(
        "`legs under 1,310 mi`. Point at the filter: the server has turned the miles into metres too, 2108240.64 of them.",
    );
    assert_eq!((q.si_plain_value.as_str(), q.si_base_unit.as_str()), ("2108240.64", "m"), "{said}");

    // A city: a place with its latitude and longitude, beside the money.
    let hotels = "hotels in London under £200";
    let out = printed(&at, &[("query", hotels)]).await.unwrap();
    let said = says(
        "`hotels in London under £200`. The server knows the names of cities too, so one of the two filters is a place, with its latitude and longitude.",
    );
    assert_eq!(
        out,
        "2 filters. Free text: hotels\n\n \
         #  bytes   as written  comparison  kind   value        from  until\n \
         1  7..16   in London   eq          place  London (GB)\n \
         2  17..28  under £200  lt          money  200 GBP\n",
        "{said}"
    );
    let answer = client
        .analyze_query(filters::request_of(&Settings::of(&[("query", hotels)])).unwrap())
        .await
        .unwrap()
        .into_inner();
    let Some(Payload::Place(p)) = &answer.filters[0].payload else { panic!("{answer:?}") };
    assert!((p.latitude - 51.5).abs() < 0.1 && (p.longitude + 0.12).abs() < 0.1, "{said}: {p:?}");
    server.stop().await;
}

#[test]
fn the_summary_line_counts_filters_and_says_when_there_is_no_free_text() {
    use turbo_client::proto::result::{AnalyzeQueryResponse, QueryStructuredFilterProto};
    let answer = |n: usize, words: &str| AnalyzeQueryResponse {
        filters: vec![QueryStructuredFilterProto::default(); n],
        free_text: words.into(),
        ..Default::default()
    };
    assert_eq!(filters::printed(&answer(0, "ships")), "No filter. Free text: ships\n");
    assert_eq!(filters::summary(&answer(1, "")), "1 filter. No free text.\n");
    assert_eq!(filters::summary(&answer(3, "a b")), "3 filters. Free text: a b\n");
}

#[tokio::test]
async fn filters_refuses_a_setting_it_does_not_know_and_a_block_with_no_query() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let why = filters::run(&Settings::of(&[nowhere, ("query", "a"), ("text", "b")])).await.unwrap_err().to_string();
    assert_eq!(why, "--text is not a setting of this block: it takes --query, --today, --server");
    let why = filters::run(&Settings::of(&[nowhere, ("query", "a"), ("query", "b")])).await.unwrap_err().to_string();
    assert_eq!(why, "--query is given twice: this block takes it once");
    let why = filters::run(&Settings::of(&[nowhere, ("today", "1872-10-02")])).await.unwrap_err().to_string();
    assert_eq!(why, "the block has no query: give --query 'text'");
}

#[tokio::test]
async fn a_multiline_filter_stays_on_one_row_with_original_byte_positions() {
    let (server, at) = served().await;
    let out = printed(&at, &[("query", "under 5\nkg")]).await.unwrap();
    assert_eq!(out.lines().count(), 4, "{out}");
    assert!(out.contains(r"0..10  under 5\u{A}kg"), "{out}");
    server.stop().await;
}
