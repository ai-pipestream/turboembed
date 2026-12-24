//! The `cosine` example, run against a real server in this process and
//! held to the same two vectors fetched through the client library, with
//! the sum done again here, and its groups, its halves, its zeros and its
//! refusals checked by hand.

use std::path::Path;

use turbo_client::{RemoteClient, RemoteEndpointConfig};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/cosine.rs"]
mod cosine;

/// A server with the tiny test model loaded, and its address. The test
/// model is not the lesson's, so the numbers here are its own.
async fn served() -> (Server, String) {
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle.display()));
    let listen = "127.0.0.1:0".parse().unwrap();
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

const TEXTS: [&str; 2] = [
    "A tall, well-dressed gentleman with fine manners and a calm face.",
    "Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.",
];

#[tokio::test]
async fn cosine_prints_the_sum_of_the_same_two_vectors_in_its_parts() {
    let (server, at) = served().await;
    let pairs = [("server", at.as_str()), ("text", TEXTS[0]), ("text", TEXTS[1])];
    let out = cosine::run(&Settings::of(&pairs)).await.unwrap();

    // The same vectors by the client library's own call, and the sum done
    // again: scaled to length 1 in f64, multiplied and added in order.
    let client = RemoteClient::new(RemoteEndpointConfig::new(at.clone()));
    let (flat, width) = client.embed_texts("tiny-bert", &TEXTS, None, None, None).await.unwrap();
    assert_eq!(width, 32);
    let scaled: Vec<Vec<f64>> = flat
        .chunks(width)
        .map(|v| {
            let length = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            v.iter().map(|x| f64::from(*x) / length).collect()
        })
        .collect();
    let products: Vec<f64> = (0..width).map(|i| scaled[0][i] * scaled[1][i]).collect();
    // 32 dimensions in eight groups of 4, and the total so far after each.
    let mut want = String::from("tiny-bert: 2 vectors of 32 numbers\n\ndimensions    adds   total\n");
    let mut total = 0.0;
    for g in 0..8 {
        let adds: f64 = products[4 * g..4 * g + 4].iter().sum();
        total += adds;
        want.push_str(&format!("     {:>2}-{:>2}  {adds:>6.3}  {total:>6.3}\n", 4 * g + 1, 4 * g + 4));
    }
    let positive: Vec<f64> = products.iter().copied().filter(|p| *p > 0.0).collect();
    let negative: Vec<f64> = products.iter().copied().filter(|p| *p < 0.0).collect();
    let line = |n: usize, sign: &str, s: f64| match n {
        1 => format!("1 product is {sign} and adds {s:.3}\n"),
        n => format!("{n} products are {sign} and add {s:.3}\n"),
    };
    want.push('\n');
    want.push_str(&line(positive.len(), "positive", positive.iter().sum()));
    want.push_str(&line(negative.len(), "negative", negative.iter().sum()));
    let c: f64 = products.iter().sum();
    let mut largest = products.clone();
    largest.sort_by(|a, b| b.partial_cmp(a).unwrap());
    if c > 0.0 {
        let (mut added, mut n) = (0.0, 0);
        while added < c / 2.0 {
            added += largest[n];
            n += 1;
        }
        want.push_str(&match n {
            1 => "the largest product alone reaches half of the cosine\n".to_owned(),
            n => format!("the {n} largest products add up to half of the cosine\n"),
        });
    }
    want.push_str(&format!("cosine {c:.3}, an angle of {:.1} degrees\n", c.clamp(-1.0, 1.0).acos().to_degrees()));
    assert_eq!(out, want);
    // The test model's vectors have length 1 already, so the cosine is
    // also the plain dot product of what the server sent.
    let dot: f64 = flat[..width].iter().zip(&flat[width..]).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    assert!((dot - c).abs() < 1e-6, "{dot} and {c}");

    // The model the block names, and a refusal in the server's own words.
    let named = cosine::run(&Settings::of(&[pairs[0], ("model", "tiny-bert"), pairs[1], pairs[2]])).await.unwrap();
    assert_eq!(named, out);
    let unknown = Settings::of(&[pairs[0], ("model", "nobody"), pairs[1], pairs[2]]);
    let why = cosine::run(&unknown).await.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
}

#[tokio::test]
async fn cosine_takes_exactly_two_texts_and_refuses_any_other_count_before_it_calls() {
    // No server is at this address, and none is asked.
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| cosine::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    assert_eq!(refused(&[nowhere]).await, "the block takes exactly two --text, and 0 were given");
    assert_eq!(refused(&[nowhere, ("text", "a")]).await, "the block takes exactly two --text, and 1 was given");
    assert_eq!(
        refused(&[nowhere, ("text", "a"), ("text", "b"), ("text", "c")]).await,
        "the block takes exactly two --text, and 3 were given"
    );
    assert_eq!(
        refused(&[nowhere, ("text", "a"), ("text", "b"), ("query", "c")]).await,
        "--query is not a setting of this block: it takes --model, --text, --server"
    );
    assert_eq!(
        refused(&[nowhere, ("text", "a"), ("text", "b"), ("model", "x"), ("model", "y")]).await,
        "--model is given twice: this block takes it once"
    );
}

/// The dimensions of each group, as `(from, to)` counted from 1.
fn spans(width: usize) -> Vec<(usize, usize)> {
    cosine::groups(&vec![1.0; width], cosine::GROUPS).iter().map(|g| (g.from, g.to)).collect()
}

#[test]
fn the_dimensions_are_in_eight_equal_groups_and_the_last_takes_the_rest() {
    assert_eq!(cosine::GROUPS, 8);
    assert_eq!(spans(256)[..2], [(1, 32), (33, 64)]);
    assert_eq!(spans(256)[7], (225, 256));
    // 30 does not divide by 8: seven groups of 3, and the last takes 9.
    assert_eq!(spans(30), [(1, 3), (4, 6), (7, 9), (10, 12), (13, 15), (16, 18), (19, 21), (22, 30)]);
    assert_eq!(spans(15)[6..], [(7, 7), (8, 15)]);
    // Eight dimensions or fewer: one group per dimension.
    assert_eq!(spans(8), (1..=8).map(|i| (i, i)).collect::<Vec<_>>());
    assert_eq!(spans(3), [(1, 1), (2, 2), (3, 3)]);
    assert!(spans(0).is_empty());
    // What each group adds, and the total so far, which ends at the sum.
    let products = [0.5, -0.25, 0.125, 0.0, 1.0, -1.0, 0.25, 0.25, 0.5, 2.0];
    let groups = cosine::groups(&products, cosine::GROUPS);
    assert_eq!(groups.len(), 8);
    let adds: Vec<f64> = groups.iter().map(|g| g.sum).collect();
    assert_eq!(adds, [0.5, -0.25, 0.125, 0.0, 1.0, -1.0, 0.25, 2.75]);
    let totals: Vec<f64> = groups.iter().map(|g| g.total).collect();
    assert_eq!(totals, [0.5, 0.25, 0.375, 0.375, 1.375, 0.375, 0.625, 3.375]);
}

#[test]
fn half_counts_the_largest_products_until_they_reach_half_the_cosine() {
    // Cosine 0.6: the largest, 0.4, is half of it or more alone.
    assert_eq!(cosine::half(&[0.1, 0.4, 0.3, -0.2], 0.6), 1);
    // Cosine 0.4 from four equal products: two reach 0.2.
    assert_eq!(cosine::half(&[0.1, 0.1, 0.1, 0.1], 0.4), 2);
    // Reaching half exactly counts.
    assert_eq!(cosine::half(&[0.25, 0.25, 0.5], 1.0), 1);
    assert_eq!(cosine::half(&[0.2, 0.3, 0.5], 1.0), 1);
    assert_eq!(cosine::half(&[0.3, 0.3, 0.4], 1.0), 2);
    // No half to reach when the cosine is 0 or less, or not a number.
    assert_eq!(cosine::half(&[0.5, -0.5], 0.0), 0);
    assert_eq!(cosine::half(&[0.1, -0.5], -0.4), 0);
    assert_eq!(cosine::half(&[f64::NAN], f64::NAN), 0);
}

#[test]
fn the_report_counts_by_sign_and_leaves_out_the_half_of_a_cosine_at_or_below_zero() {
    let report = cosine::report(&cosine::sum(&[0.6, 0.8, 0.0], &[0.8, -0.6, 0.0]));
    assert_eq!(
        report,
        "dimensions    adds   total\n       1-1   0.480   0.480\n       2-2  -0.480   0.000\n       3-3   0.000   0.000\n\n\
         1 product is positive and adds 0.480\n1 product is negative and adds -0.480\n\
         cosine 0.000, an angle of 90.0 degrees\n"
    );
    let report = cosine::report(&cosine::sum(&[1.0, 0.0], &[-1.0, 0.0]));
    assert!(report.ends_with("cosine -1.000, an angle of 180.0 degrees\n"), "{report}");
    assert!(!report.contains("half"), "{report}");
    let report = cosine::report(&cosine::sum(&[0.6, 0.8], &[0.6, 0.8]));
    assert!(
        report
            .ends_with("the largest product alone reaches half of the cosine\ncosine 1.000, an angle of 0.0 degrees\n")
    );
    assert!(report.contains("2 products are positive and add 1.000\n0 products are negative and add 0.000\n"));
}

/// A model may answer zeros for a text with nothing in it to embed. It
/// points nowhere: every product is 0, the cosine 0 and the angle 90
/// degrees, as the page draws it, never NaN.
#[test]
fn a_vector_of_zeros_adds_up_to_a_cosine_of_zero() {
    assert_eq!(cosine::unit(&[0.0, 0.0, 0.0, 0.0]), [0.0; 4]);
    assert_eq!(cosine::unit(&[3.0, 0.0, 0.0, -4.0]), [0.6, 0.0, 0.0, -0.8]);
    let sum = cosine::sum(&cosine::unit(&[0.0; 4]), &cosine::unit(&[3.0, 0.0, 0.0, -4.0]));
    assert_eq!((sum.cosine, sum.positive, sum.negative, sum.half), (0.0, (0, 0.0), (0, 0.0), 0));
    let report = cosine::report(&sum);
    assert!(report.ends_with("0 products are negative and add 0.000\ncosine 0.000, an angle of 90.0 degrees\n"));
    assert!(!report.contains("NaN"), "{report}");
}

/// A number that rounds to zero prints `0.000`, as the page prints it:
/// the lesson's description and Passepartout's sentence add `-0.0002`
/// in dimensions 97 to 128, which printed `-0.000` before.
#[test]
fn a_number_that_rounds_to_zero_prints_without_a_minus_sign() {
    assert_eq!(cosine::f3(-0.0002), "0.000");
    assert_eq!(cosine::f3(-0.0004999), "0.000");
    assert_eq!(cosine::f3(-0.0005001), "-0.001");
    assert_eq!(cosine::f3(0.0), "0.000");
    assert_eq!(cosine::f3(-0.0), "0.000");
    assert_eq!(cosine::f3(-0.076), "-0.076");
    // A group that adds a hair below zero, a total a hair below zero, and a cosine a hair below zero.
    let report = cosine::report(&cosine::sum(&[0.6, 0.8, 0.0], &[0.8, -0.6003, 0.0]));
    assert_eq!(
        report,
        "dimensions    adds   total\n       1-1   0.480   0.480\n       2-2  -0.480   0.000\n       3-3   0.000   0.000\n\n\
         1 product is positive and adds 0.480\n1 product is negative and adds -0.480\n\
         cosine 0.000, an angle of 90.0 degrees\n"
    );
    assert!(!report.contains("-0.000"), "{report}");
    let report = cosine::report(&cosine::sum(&[0.0001, 1.0], &[-1.0, 0.0]));
    assert!(report.contains("   1-1   0.000   0.000\n"), "{report}");
    assert!(report.contains("1 product is negative and adds 0.000\n"), "{report}");
}
