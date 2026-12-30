//! The `values` example, run against a real server in this process (it
//! must serve a model to start; the six steps read none): the lesson's
//! printed block, the two changes the lesson asks the reader to make,
//! the rule that joins annotations into mentions, every number the
//! lesson's prose states that the answer has, and the refusals.

use std::path::{Path, PathBuf};

use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, NumberAnnotation, OffsetMode, TemporalAnnotation, TimeAnnotation, TypedResultOptions,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/values.rs"]
mod values;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the tiny test model loaded, and its address. A server
/// starts with a model; the six steps read none.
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

/// The lesson's `text` lines and the block the program prints for them,
/// read out of the lesson: the `text:` lines of its `turbo run values`
/// block, and the `text` fence after the link to the program.
fn lesson() -> (Vec<String>, String) {
    let page = page();
    let block = &page[page.find("```turbo run values\n").expect("a values block")..];
    let block = &block[..block[3..].find("```").expect("the end of the block") + 3];
    let lines = block.lines().filter_map(|l| l.strip_prefix("text: ")).map(str::to_owned).collect();
    let after = &page[page.find("[values program](../examples/values.rs)").expect("the link to the program")..];
    let fence = &after[after.find("```text\n").expect("the printed block") + 8..];
    (lines, fence[..fence.find("```").expect("the end of the printed block")].to_owned())
}

/// The lesson says `sentence`, whatever its line breaks: a test that
/// holds a number it states quotes it, so a change of the text shows.
fn says(sentence: &str) -> String {
    let flat = page().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
    format!("the lesson says: {sentence}")
}

async fn printed(at: &str, text: &[&str]) -> Result<String, String> {
    let mut pairs = vec![("server", at)];
    pairs.extend(text.iter().map(|t| ("text", *t)));
    values::run(&Settings::of(&pairs)).await.map_err(|why| why.to_string())
}

/// The rows of a printed mentions table, split at runs of two spaces or
/// more (no cell of these texts holds two spaces running).
fn rows(out: &str) -> Vec<Vec<String>> {
    let table = out.split_once("\n\n").map(|(_, t)| t).unwrap_or_default();
    table
        .lines()
        .skip(1)
        .map(|l| l.split("  ").map(str::trim).filter(|c| !c.is_empty()).map(str::to_owned).collect())
        .collect()
}

/// Every annotation of `text` as the six steps wrote it, by the
/// program's own call: (layer, start, end, value).
async fn annotations(at: &str, text: &str) -> Vec<(String, u32, u32, Value)> {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.to_owned(),
        steps: values::STEPS.map(str::to_owned).to_vec(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let answer = values::analyzed(at, request).await.unwrap();
    let mut out = Vec::new();
    for layer in &answer.typed.unwrap().layers {
        for a in &layer.annotations {
            out.push((layer.id.clone(), a.spans[0].start, a.spans[0].end, a.value.clone().unwrap()));
        }
    }
    out
}

/// The one annotation of `layer` over the bytes of `written` in `text`.
fn at_of<'a>(all: &'a [(String, u32, u32, Value)], text: &str, layer: &str, written: &str) -> &'a Value {
    let start = text.find(written).unwrap_or_else(|| panic!("`{written}` is not in the text")) as u32;
    let end = start + written.len() as u32;
    let found: Vec<_> = all.iter().filter(|r| r.0 == layer && r.1 == start && r.2 == end).collect();
    assert_eq!(found.len(), 1, "annotations of {layer} over `{written}`: {all:?}");
    &found[0].3
}

/// The annotations a summary line counts: the five counts after its colon.
fn annotations_in(summary: &str) -> usize {
    let counts = summary.split_once(": ").unwrap().1.split_once('.').unwrap().0;
    counts.split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse::<usize>().ok()).sum()
}

fn time(v: &Value) -> &TimeAnnotation {
    let Value::Time(t) = v else { panic!("not a time: {v:?}") };
    t
}

fn temporal(v: &Value) -> &TemporalAnnotation {
    let Value::Temporal(t) = v else { panic!("not a date: {v:?}") };
    t
}

fn number(v: &Value) -> &NumberAnnotation {
    let Value::Number(n) = v else { panic!("not a number: {v:?}") };
    n
}

#[tokio::test]
async fn values_prints_the_lessons_block_and_its_two_changes() {
    let (server, at) = served().await;
    let (lines, block) = lesson();
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    assert_eq!(lines.len(), 4, "the lesson's notice has four lines");
    let out = printed(&at, &lines).await.unwrap();
    assert_eq!(out, block, "the lesson's block under `values program` is the program's output");
    assert!(out.lines().all(|l| !l.ends_with(' ')), "no line ends with a space:\n{out}");
    assert_eq!(rows(&out).len(), 12, "{}", says("This notice has 12:"));
    assert!(out.contains(" in 414 bytes: "), "{}", says("To a program, the notice is 414 bytes of text."));

    // Without the dateline: no date, and the times that need one read no value.
    let dateline = "London, 2 October 1872. ";
    says("Delete `London, 2 October 1872. ` from the box");
    let first = lines[0].strip_prefix(dateline).expect("the first line starts with the dateline");
    let undated = printed(&at, &[first, lines[1], lines[2], lines[3]]).await.unwrap();
    let head = undated.lines().next().unwrap();
    assert_eq!(
        head,
        "11 mentions in 390 bytes: 11 numbers, 4 amounts of money, 3 quantities, 0 dates and 4 times. \
         No document date was selected.",
        "{}",
        says("The line above the picture says that no document date was selected, and the date column is empty.")
    );
    let table = rows(&undated);
    let row = |written: &str| table.iter().find(|r| r[2] == written).unwrap_or_else(|| panic!("{undated}"));
    assert_eq!(
        row("in 80 days")[3..],
        ["80", "no value"],
        "{}",
        says("`in 80 days` is still found, but as a time with no value.")
    );
    assert_eq!(row("tonight at 8.45 p.m.")[3..], ["8.45", "no value"], "{undated}");
    assert_eq!(row("22 October")[3..], ["22", "no value"], "{undated}");
    assert_eq!(row("138 hr")[3..], ["138", "138 hr", "PT138H"], "{undated}");
    assert_eq!(annotations_in(head), 22, "22 annotations without the dateline: {head}");
    let lessons = out.lines().next().unwrap();
    assert_eq!(annotations_in(lessons), 27, "{}", says("That makes 27 annotations and one document date."));

    // `2,800 t`: `t` is a unit, so row 6 is a quantity.
    let tons = lines[2].replace("2,800 tons", "2,800 t");
    assert_ne!(tons, lines[2]);
    let changed = printed(&at, &[lines[0], lines[1], &tons, lines[3]]).await.unwrap();
    let said = says("Row 6 becomes a quantity, and the line above the picture counts 4 of them.");
    assert!(
        changed.starts_with("12 mentions in 411 bytes: 13 numbers, 4 amounts of money, 4 quantities, "),
        "{said}\n{changed}"
    );
    assert_eq!(rows(&changed)[5][1..], ["214..221", "2,800 t", "2800", "2800 t"], "{said}\n{changed}");
    server.stop().await;
}

#[tokio::test]
async fn annotations_that_touch_are_two_mentions_and_none_prints_the_summary_alone() {
    let (server, at) = served().await;
    // `£2,000` ends where `£3,000` starts: they touch and do not overlap.
    let out = printed(&at, &["£2,000£3,000"]).await.unwrap();
    assert_eq!(
        out,
        "2 mentions in 14 bytes: 2 numbers, 2 amounts of money, 0 quantities, 0 dates and 0 times. \
         No document date was selected.\n\n \
         #  bytes  as written  number  money     quantity  date  time\n \
         1  0..7   £2,000      2000    2000 GBP\n \
         2  7..14  £3,000      3000    3000 GBP\n"
    );
    // Nothing found: the summary line alone.
    let none = printed(&at, &["No figure at all."]).await.unwrap();
    assert_eq!(
        none,
        "0 mentions in 17 bytes: 0 numbers, 0 amounts of money, 0 quantities, 0 dates and 0 times. \
         No document date was selected.\n"
    );
    // One of each: the singular forms.
    let one = printed(&at, &["It cost £5."]).await.unwrap();
    assert!(one.starts_with("1 mention in 12 bytes: 1 number, 1 amount of money, 0 quantities, "), "{one}");
    server.stop().await;
}

#[test]
fn the_mention_rule_joins_overlaps_only() {
    use values::{Annotation, Kind, mentions};
    let r = |kind, start, end| Annotation { kind, start, end, value: format!("{start}") };
    // Out of order, an overlap, an annotation inside another and two that touch.
    let all = [
        r(Kind::Number, 12, 14),
        r(Kind::Money, 0, 5),
        r(Kind::Number, 1, 5),
        r(Kind::Time, 4, 9),
        r(Kind::Date, 9, 12),
    ];
    let found = mentions(&all);
    let spans: Vec<(u32, u32, usize)> = found.iter().map(|m| (m.start, m.end, m.annotations.len())).collect();
    assert_eq!(spans, [(0, 9, 3), (9, 12, 1), (12, 14, 1)]);
    assert_eq!(found[0].cell(Kind::Number), "1");
    assert_eq!(found[0].cell(Kind::Quantity), "");
}

#[test]
fn an_annotation_of_several_spans_runs_from_the_first_start_to_the_last_end_and_a_missing_layer_is_empty() {
    use turbo_client::proto::result::{
        DocumentGraphResponse, SpanFragment, TypedAnnotation, TypedDocumentResult, TypedLayer,
    };
    let span = |start, end| SpanFragment { start, end, ..Default::default() };
    let times = TypedLayer {
        id: "turbo:times".into(),
        annotations: vec![TypedAnnotation {
            spans: vec![span(5, 6), span(10, 19)],
            value: Some(Value::Time(TimeAnnotation {
                kind: "daterange".into(),
                grain: "day".into(),
                ..Default::default()
            })),
            ..Default::default()
        }],
        ..Default::default()
    };
    // Only the times layer: the other five are read as empty, as the page reads them.
    let answer = DocumentGraphResponse {
        source_text: "from 2 to 5 October".into(),
        typed: Some(TypedDocumentResult { layers: vec![times], ..Default::default() }),
        ..Default::default()
    };
    let doc = values::Doc::read(&answer).unwrap();
    let spans: Vec<(u32, u32)> = doc.annotations.iter().map(|r| (r.start, r.end)).collect();
    assert_eq!(spans, [(5, 19)], "the page's rule: the first span's start, the last span's end");
    assert_eq!(doc.date, None);
    assert!(doc.printed().contains(" 1  5..19  2 to 5 October"), "{}", doc.printed());
}

#[tokio::test]
async fn the_answer_has_every_number_the_lesson_states() {
    let (server, at) = served().await;
    let (lines, _) = lesson();
    let text = lines.join("\n");
    let all = annotations(&at, &text).await;

    let n = number(at_of(&all, &text, "turbo:numbers", "8.45"));
    let said = says("For `8.45` the `coefficient` is `845` and the `scale` is 2");
    assert_eq!((n.coefficient.as_str(), n.scale, n.plain_value.as_str()), ("845", 2, "8.45"), "{said}");
    let numbers: Vec<_> = all.iter().filter(|r| r.0 == "turbo:numbers").map(|r| (r.1, r.2, number(&r.3))).collect();
    assert_eq!(numbers.len(), 13, "{}", says("It found 13 numbers and removed the thousands separators"));
    for (start, end, n) in &numbers {
        assert_eq!(n.notation, "latin-us", "{}", says("It's `latin-us` for all 13:"));
        let said = says("This notice has none of those, so the two fields always say `one` and `none`.");
        assert_eq!((n.multiplier.as_str(), n.marker.as_str()), ("one", "none"), "{said}");
        let digits = n.numeral_span.as_ref().unwrap();
        assert_eq!((digits.start, digits.end), (*start, *end), "{}", says("`numeral_span` is where its digits are"));
    }
    let said = says("so `20,000` became 20000 and `1,310` became 1310.");
    for (written, plain) in [("20,000", "20000"), ("1,310", "1310")] {
        assert_eq!(number(at_of(&all, &text, "turbo:numbers", written)).plain_value, plain, "{said}");
    }

    // The two amounts of the bet, written in two ways, are the same value, and add up.
    says("`£20,000` and `20,000 pounds` both become 20000 GBP, and `in 80 days` becomes 1872-12-21.");
    let mut sum = 0;
    for written in ["£20,000", "20,000 pounds"] {
        let Value::Money(m) = at_of(&all, &text, "turbo:money", written) else { panic!() };
        assert_eq!((m.currency.as_str(), m.plain_amount.as_str()), ("GBP", "20000"), "{written}");
        sum += m.plain_amount.parse::<u32>().unwrap();
    }
    assert_eq!(sum, 40_000, "{}", says("That gives 40000 GBP"));

    let first = temporal(at_of(&all, &text, "turbo:temporal", "2 October 1872"));
    let said = says(
        "so its `origin` is `ABSOLUTE`. The field `iso` has it as `1872-10-02`. `year`, `period` and `day` have it as three numbers: 1872, 10 and 2.",
    );
    assert_eq!(
        (first.origin.as_str(), first.iso.as_str(), first.year, first.period, first.day),
        ("ABSOLUTE", "1872-10-02", 1872, 10, 2),
        "{said}"
    );
    let later = temporal(at_of(&all, &text, "turbo:temporal", "in 80 days"));
    assert_eq!(
        (later.origin.as_str(), later.iso.as_str()),
        ("RELATIVE", "1872-12-21"),
        "{}",
        says("Its `origin` is `RELATIVE`")
    );

    let day = time(at_of(&all, &text, "turbo:times", "2 October 1872"));
    let night = time(at_of(&all, &text, "turbo:times", "tonight at 8.45 p.m."));
    let eighty = time(at_of(&all, &text, "turbo:times", "in 80 days"));
    let hours = time(at_of(&all, &text, "turbo:times", "138 hr"));
    let october = time(at_of(&all, &text, "turbo:times", "22 October"));
    let said = says("| 2 October 1872 | -3068841600 | 35,519 days of 86,400 seconds before 1970 |");
    assert_eq!(day.start, Some(-3068841600), "{said}");
    assert_eq!(day.start.unwrap(), -35_519 * 86_400, "{said}");
    let said = says("| tonight at 8.45 p.m. | -3068766900 | 74,700 seconds later: 20 hours and 45 minutes |");
    assert_eq!(night.start, Some(-3068766900), "{said}");
    assert_eq!(night.start.unwrap() - day.start.unwrap(), 74_700, "{said}");
    assert_eq!(20 * 3_600 + 45 * 60, 74_700, "{said}");
    let said = says("| 22 October | -3067113600 | 20 days after 2 October |");
    assert_eq!(october.start, Some(-3067113600), "{said}");
    assert_eq!(october.start.unwrap() - day.start.unwrap(), 20 * 86_400, "{said}");
    let said = says("| in 80 days | -3061929600 | 80 days after 2 October |");
    assert_eq!(eighty.start, Some(-3061929600), "{said}");
    assert_eq!(eighty.start.unwrap() - day.start.unwrap(), 80 * 86_400, "{said}");
    says("Now a program can tell that 22 October comes before the day Fogg has to be back");
    assert!(october.start < eighty.start);
    assert_eq!(hours.start, None, "{}", says("is a length of time and not a moment, so it has no `start`."));
    let said = says("It has a `duration_ms` instead: 496800000, which is 138 × 3,600,000 milliseconds.");
    assert_eq!(hours.duration_ms, Some(496_800_000), "{said}");
    assert_eq!(138 * 3_600_000, 496_800_000, "{said}");
    assert!(
        october.ambiguous && october.timex == "XXXX-10-22",
        "{}",
        says("in the `timex` the year stays `XXXX`, and `ambiguous` is set.")
    );
    // Dated a month later, the same words are the 22 October of the next year.
    let november = "London, 2 November 1872. She is due on 22 October.";
    let next = annotations(&at, november).await;
    let next = time(at_of(&next, november, "turbo:times", "22 October"));
    let said = says(
        "This one takes the first 22 October on or after the document date, and it tells you that it had to guess",
    );
    assert_eq!(next.start, Some(-3067113600 + 365 * 86_400), "{said}");
    assert!(next.ambiguous, "{said}");
    let table: Vec<(&str, &str, &str)> = [day, eighty, night, hours, october]
        .iter()
        .map(|t| (t.kind.as_str(), t.grain.as_str(), t.timex.as_str()))
        .collect();
    says("| tonight at 8.45 p.m. | datetime | minute | 1872-10-02T20:45 |");
    assert_eq!(
        table,
        [
            ("date", "day", "1872-10-02"),
            ("date", "day", "1872-12-21"),
            ("datetime", "minute", "1872-10-02T20:45"),
            ("duration", "hour", "PT138H"),
            ("date", "day", "XXXX-10-22")
        ]
    );

    // The same six bytes are a quantity too.
    let Value::Quantity(q) = at_of(&all, &text, "turbo:quantities", "138 hr") else { panic!() };
    let said = says("The quantity step found the same six characters and gave them the unit `hr`.");
    assert_eq!(q.unit, "hr", "{said}");
    let Value::Quantity(p) = at_of(&all, &text, "turbo:quantities", "5%") else { panic!() };
    assert!(
        p.unit == "%" && p.is_percent,
        "{}",
        says("A percentage counts as a quantity too. Its unit is `%`, and `is_percent` is set.")
    );
    let Value::DocumentDate(d) = at_of(&all, &text, "turbo:document-date", "2 October 1872") else { panic!() };
    assert_eq!(
        d.iso,
        "1872-10-02",
        "{}",
        says("| `turbo-numeric:document-date` | the day to count from | 1872-10-02 |")
    );

    // The short texts the lesson writes out.
    let german = annotations(&at, "20.000 Euro").await;
    let said =
        says("A German `20.000 Euro`, which is twenty thousand euros, comes back as 20.000 EUR, which is twenty.");
    let n = number(at_of(&german, "20.000 Euro", "turbo:numbers", "20.000"));
    assert_eq!((n.coefficient.as_str(), n.scale, n.plain_value.as_str()), ("20000", 3, "20.000"), "{said}");
    let Value::Money(m) = at_of(&german, "20.000 Euro", "turbo:money", "20.000 Euro") else { panic!() };
    assert_eq!((m.currency.as_str(), m.plain_amount.as_str()), ("EUR", "20.000"), "{said}");
    let flour = annotations(&at, "3 pounds of flour").await;
    assert!(
        flour.iter().all(|r| r.0 != "turbo:money"),
        "{}: {flour:?}",
        says("In `3 pounds of flour` the pounds are a weight, and the step doesn't take them for money.")
    );
    // The currency by a sign on either side, a sign with its country, a word and the code.
    says(
        "**a sign** in front, as in `£20`, or right behind it, as in `20£`. `$` is read as USD, `€` as EUR, `£` as GBP and `¥` as JPY",
    );
    says("`CA$20` is CAD and `A$20` is AUD;");
    says("**a word** after it, such as `dollars`, `euros`, `pounds` or `yen`;");
    says("**the code** itself, as in `EUR 20` or `20 EUR`.");
    for (written, code) in [
        ("£20", "GBP"),
        ("20£", "GBP"),
        ("$20", "USD"),
        ("€20", "EUR"),
        ("¥20", "JPY"),
        ("CA$20", "CAD"),
        ("A$20", "AUD"),
        ("20 dollars", "USD"),
        ("20 euros", "EUR"),
        ("20 pounds", "GBP"),
        ("20 yen", "JPY"),
        ("EUR 20", "EUR"),
        ("20 EUR", "EUR"),
    ] {
        let found = annotations(&at, written).await;
        let Value::Money(m) = at_of(&found, written, "turbo:money", written) else { panic!() };
        assert_eq!((m.currency.as_str(), m.plain_amount.as_str()), (code, "20"), "{written}");
    }
    let said = says("so `mL` is a unit and `ML` isn't.");
    for (written, unit) in [("5 mL", Some("mL")), ("5 ML", None)] {
        let found = annotations(&at, written).await;
        let units: Vec<_> = found
            .iter()
            .filter_map(|r| match &r.3 {
                Value::Quantity(q) => Some(q.unit.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(units, unit.into_iter().collect::<Vec<_>>(), "{said} {written}");
    }
    let morning = annotations(&at, "5 in the morning").await;
    assert!(
        morning.iter().all(|r| r.0 != "turbo:quantities"),
        "{}: {morning:?}",
        says("If the list had `in` for inches, `5 in the morning` would be five inches.")
    );
    server.stop().await;
}

#[tokio::test]
async fn values_refuses_a_setting_it_does_not_know_and_a_block_with_no_text() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let why = values::run(&Settings::of(&[nowhere, ("text", "a"), ("query", "b")])).await.unwrap_err().to_string();
    assert_eq!(why, "--query is not a setting of this block: it takes --text, --server");
    let why = values::run(&Settings::of(&[nowhere])).await.unwrap_err().to_string();
    assert_eq!(why, "the block has no text: give one or more --text 'line'");
    // An escape stands for its character.
    assert_eq!(values::unescaped("\\u{A3}5 \\u{zz}"), "£5 \\u{zz}");
}

#[tokio::test]
async fn the_first_full_date_may_precede_the_dateline_and_a_month_cannot_replace_it() {
    let (server, at) = served().await;
    let bet = "The bet was made on 2 October 1872. London, 3 October 1872. The train leaves in 2 days.";
    says(bet);
    let got = printed(&at, &[bet]).await.unwrap();
    assert!(got.contains("The document date is 1872-10-02."), "{got}");
    assert!(got.lines().any(|line| line.contains("in 2 days") && line.ends_with("1872-10-04")), "{got}");

    let fare = "In Sydney the fare is $40.";
    says(fare);
    let got = printed(&at, &["February 2020. In 2 days.", fare]).await.unwrap();
    assert!(got.contains("No document date was selected."), "{got}");
    assert!(got.contains("2020-02") && got.contains("no value") && got.contains("40 USD"), "{got}");
    server.stop().await;
}

#[tokio::test]
async fn a_mention_that_crosses_lines_still_fits_one_row() {
    let (server, at) = served().await;
    let out = printed(&at, &["5,000.10", "GBP. 20", "kg. 2", "October 1872."]).await.unwrap();
    assert_eq!(out.lines().count(), 6, "{out}");
    for (range, text) in [("0..12", r"5,000.10\u{A}GBP"), ("14..19", r"20\u{A}kg"), ("21..35", r"2\u{A}October 1872")] {
        assert!(out.lines().any(|l| l.contains(range) && l.contains(text)), "{out}");
    }

    let same_day = "13 March 2024. On 13 March.";
    let all = annotations(&at, same_day).await;
    let start = time(at_of(&all, same_day, "turbo:times", "13 March 2024")).start;
    assert_eq!(start, Some(1_710_288_000));
    assert_eq!(all.iter().filter(|r| r.0 == "turbo:times" && time(&r.3).start == start).count(), 2);
    server.stop().await;
}
