//! The `quantize` example, run against a real server in this process
//! that serves the tiny test model under the lesson's model name: the
//! form of the printout, the server's codes and bits held to their two
//! rules, and the refusals. The lesson's own numbers need its model, and
//! the browser tests hold them
//! (`demo/web/e2e/learn-quantization-numbers.test.ts`).

use std::path::{Path, PathBuf};

use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_manual_examples::book::{Model, Ranges, evenly, sentences};

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/quantize.rs"]
mod quantize;

use quantize::{bit, f4, report};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the tiny test model under the name of the lesson's, and its address.
async fn served() -> (Server, String) {
    let bundle = root().join("testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=potion-base-8M,bundle={},device=cpu,sessions=1", bundle.display()));
    let listen = "127.0.0.1:0".parse().unwrap();
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

/// The code of `x` by the server's rule (`core/src/quantize.rs`).
fn code(x: f32, ranges: &Ranges, d: usize) -> i8 {
    (((x - ranges.low[d]) / ranges.step(d)).floor().clamp(0.0, 255.0) as i32 - 128) as i8
}

#[tokio::test]
async fn the_printout_has_the_form_the_lesson_shows() {
    let (server, at) = served().await;
    let page = std::fs::read_to_string(root().join("manual/vectors/quantization.md")).unwrap();
    let (_, after) = page.split_once("[quantize program](../examples/quantize.rs)").expect("the program");
    let (_, printed) = after.split_once("```text\n").expect("the printout");
    let lesson: Vec<&str> = printed.lines().take_while(|line| *line != "```").collect();
    let pairs = [
        ("server", at.as_str()),
        ("model", "potion-base-8M"),
        ("sample", "alice_in_wonderland.txt"),
        ("calibrate", "100"),
        ("text", "a cat that can disappear"),
    ];
    let out = quantize::run(&Settings::of(&pairs)).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    // This model's vectors have 32 numbers, the lesson's have 256.
    assert_eq!(lines[0], lesson[0].replace("256 dimensions", "32 dimensions"));
    assert_eq!(lines[1..3], lesson[1..3], "how int8 is calibrated, and an empty line");
    let headings =
        |line: &str| line.split("  ").map(str::trim).filter(|h| !h.is_empty()).map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(headings(lines[3]), headings(lesson[3]));
    let numbered = |line: &&str| line.split_whitespace().next().unwrap().to_owned();
    assert_eq!(lines[4..12].iter().map(numbered).collect::<Vec<_>>(), ["1", "2", "3", "4", "5", "6", "7", "8"]);
    assert!(lines.last().unwrap().starts_with("cosine with the int8 codes read back: 0.9"), "{out}");

    // A sample of two sentences.
    let short = quantize::run(&Settings::of(&[
        ("server", &at),
        ("model", "potion-base-8M"),
        ("sample", "company.txt"),
        ("text", "Apple"),
    ]))
    .await
    .unwrap();
    assert!(
        short.starts_with(
            "\"Apple\": 32 dimensions from potion-base-8M\nint8 calibrated on 2 sentences of company.txt\n\n"
        ),
        "{short}"
    );
    server.stop().await;
}

#[tokio::test]
async fn one_call_answers_with_a_vector_its_codes_and_its_signs() {
    let (server, at) = served().await;
    let model = Model::of(&Settings::of(&[("server", &at), ("model", "potion-base-8M")])).await.unwrap();
    let text = std::fs::read_to_string(turbo_manual_examples::samples::samples().join("constitution.txt")).unwrap();
    let book = sentences(&at, text).await.unwrap();
    let sample = evenly(&book, 10);
    let ranges = Ranges::of(&model.vectors(&sample).await.unwrap());
    let texts: Vec<&str> = book.iter().map(String::as_str).collect();
    let forms = model.forms(&texts, &ranges).await.unwrap();
    assert_eq!(
        forms.float32,
        model.vectors(&texts).await.unwrap(),
        "the vectors are the same with and without the codes"
    );
    let (mut inside, mut outside) = (0, 0);
    for ((vector, codes), bits) in forms.float32.iter().zip(&forms.int8).zip(&forms.binary) {
        assert_eq!((vector.len(), codes.len(), bits.len()), (32, 32, 4));
        for (d, &x) in vector.iter().enumerate() {
            assert_eq!((codes[d], bit(bits, d)), (code(x, &ranges, d), u8::from(x > 0.0)), "dimension {}", d + 1);
            // Read back, a value in its range is off by half a step at most, and one outside it is the nearest end.
            let (back, step) = (ranges.value(d, codes[d]), f64::from(ranges.step(d)));
            if x < ranges.low[d] {
                outside += 1;
                assert!((back - f64::from(ranges.low[d])).abs() <= 0.501 * step);
            } else if x > ranges.high[d] {
                outside += 1;
                assert_eq!(back, f64::from(ranges.high[d]));
            } else {
                inside += 1;
                assert!((back - f64::from(x)).abs() <= 0.501 * step, "{x} reads back as {back}");
            }
        }
    }
    assert!(inside > 0 && outside > 0, "ten sentences do not have every value: {inside} inside, {outside} outside");
    server.stop().await;
}

#[test]
fn a_report_has_a_second_table_when_a_value_is_outside_its_range() {
    let ranges = Ranges { low: vec![-1.0, -1.0, 0.25], high: vec![1.0, 1.0, 0.25] };
    let row = |v: [f32; 3]| {
        let codes: Vec<i8> = (0..3).map(|d| code(v[d], &ranges, d)).collect();
        let bits = (0..3).fold(0u8, |bits, d| bits | u8::from(v[d] > 0.0) << (7 - d));
        report(&v, &codes, &[bits], &ranges)
    };
    let all = "dimension  float32   lowest  highest  int8  reads back  bit\n\
              \u{20}       1  -1.0000  -1.0000   1.0000  -128     -0.9961    0\n\
              \u{20}       2   0.0000  -1.0000   1.0000    -1      0.0000    0\n\
              \u{20}       3   0.2500   0.2500   0.2500  -128      0.2500    1\n\
               \n\
               every value is inside its range\n\
               \n\
               cosine with the int8 codes read back: 1.0000\n";
    assert_eq!(row([-1.0, 0.0, 0.25]), all);
    let one = row([-1.0, 2.0, 0.25]);
    assert!(one.contains("\n\n1 of the 3 values is outside its range\n\ndimension "), "{one}");
    assert!(one.contains("\n        2   2.0000  -1.0000   1.0000   127      1.0000    1\n\ncosine "), "{one}");
    let two = row([-3.0, 2.0, 0.25]);
    assert!(two.contains("\n\n2 of the 3 values are outside their range\n\n"), "{two}");
}

#[test]
fn a_number_that_rounds_to_zero_has_no_sign_and_the_first_dimension_is_the_top_bit() {
    assert_eq!([-0.00004, 0.00004, -0.00006, 1.0].map(f4), ["0.0000", "0.0000", "-0.0001", "1.0000"]);
    let bits = [0b1000_0001, 0b0100_0000];
    assert_eq!((0..16).filter(|&d| bit(&bits, d) == 1).collect::<Vec<_>>(), [0, 7, 9]);
}

#[tokio::test]
async fn a_malformed_command_is_refused_before_any_call() {
    // No server is at this address, and none is asked.
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| quantize::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    let (sample, text) = (("sample", "company.txt"), ("text", "Apple"));
    assert_eq!(refused(&[nowhere, sample]).await, "the block has no text: give --text 'text'");
    assert!(refused(&[nowhere, text]).await.starts_with("the block has no sample: give --sample and one of alice"));
    assert_eq!(
        refused(&[nowhere, sample, text, ("calibrate", "some")]).await,
        "--calibrate `some` is not a whole number of at least 1: it is how many sentences int8 is calibrated on"
    );
    assert_eq!(
        refused(&[nowhere, sample, text, ("candidates", "40")]).await,
        "--candidates is not a setting of this block: it takes --calibrate, --model, --sample, --text, --server"
    );
    assert_eq!(refused(&[nowhere, sample, text, text]).await, "--text is given twice: this block takes it once");
}

#[test]
fn a_zero_vector_has_no_cosine() {
    let ranges = Ranges { low: vec![-1.; 8], high: vec![1.; 8] };
    let out = quantize::report(&[0.; 8], &[0; 8], &[0], &ranges);
    assert!(out.contains("cosine is undefined"), "{out}");
}

#[tokio::test]
async fn one_example_and_a_multiline_text_fit_in_the_heading() {
    let (server, at) = served().await;
    let out = quantize::run(&Settings::of(&[
        ("server", &at),
        ("model", "potion-base-8M"),
        ("sample", "company.txt"),
        ("text", "a\ncat"),
        ("calibrate", "1"),
    ]))
    .await
    .unwrap();
    assert!(out.starts_with(r#""a\u{A}cat": "#), "{out}");
    assert!(out.contains("calibrated on 1 sentence of company.txt"), "{out}");
    server.stop().await;
}
