//! The `kmeans` example, run against a real server in this process and
//! held to the library's own trainer called on the same vectors, and its
//! lines, its table and its refusals checked by hand.

use std::path::Path;

use turbo_analysis::{ModelRef, Tag};
use turbo_analysis_embed::{VoronoiOptions, train_voronoi_centroids};
use turbo_client::{RemoteClient, RemoteEndpointConfig};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/kmeans.rs"]
mod kmeans;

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

const TEXTS: [&str; 9] = [
    "The steamer sailed through the Suez Canal.",
    "A storm battered the small boat near Hong Kong.",
    "The ship reached Liverpool a few minutes late.",
    "The train rushed across India toward Calcutta.",
    "An engine pulled the cars over the wide prairie.",
    "The railway stopped where the jungle began.",
    "Fogg staked twenty thousand pounds on the journey.",
    "The detective chased a man who robbed the bank.",
    "He paid for an elephant with a pile of banknotes.",
];

/// The library's centroids for the tiny model's vectors, `k` 3 from `seed`.
fn trained(width: usize, flat: &[f32], seed: u64) -> turbo_analysis_embed::VoronoiCentroids {
    let model = ModelRef { id: "tiny-bert".into(), revision: String::new(), sha256: String::new() };
    let options =
        VoronoiOptions { num_centroids: 3, max_iters: 0, seed, tag_set_name: "cells".into(), temperature: 0.1 };
    train_voronoi_centroids(model, width, flat, &options).unwrap()
}

#[tokio::test]
async fn kmeans_prints_what_the_library_trains_from_the_same_vectors() {
    let (server, at) = served().await;
    let mut pairs = vec![("server", at.as_str()), ("k", "3"), ("seed", "2"), ("restarts", "5")];
    pairs.extend(TEXTS.map(|text| ("text", text)));
    let out = kmeans::run(&Settings::of(&pairs)).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    // No model named: the first embedding model the server serves.
    assert_eq!(lines[0], "tiny-bert: 9 texts, vectors of 32 numbers, 3 clusters from seed 2", "{out}");
    assert_eq!((lines[1], lines[12]), ("", ""), "{out}");
    assert_eq!(lines[2], "cluster  cosine  text", "{out}");
    assert!(out.ends_with('\n') && lines.len() == 15, "{out}");

    // The same vectors by the client library's own call, and the centroids
    // the library trains from them.
    let client = RemoteClient::new(RemoteEndpointConfig::new(at.clone()));
    let (flat, width) = client.embed_texts("tiny-bert", &TEXTS, None, None, None).await.unwrap();
    let theirs = trained(width, &flat, 2);
    let head = theirs.label_centroids();
    let three = |x: f64| format!("{x:.3}");

    // Each text's cluster worked out here: its vector scaled to length 1, its
    // dot product with each trained centroid, the first largest winning.
    let mut want: Vec<(usize, f64, &str)> = Vec::new();
    for (vector, text) in flat.chunks(width).zip(TEXTS) {
        let length = vector.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        let mut best = (0, f64::NEG_INFINITY);
        for c in 0..3 {
            let centroid = head.centroid_of(Tag(c as u16));
            let cosine: f64 = vector.iter().zip(centroid).map(|(x, y)| f64::from(*x) / length * f64::from(*y)).sum();
            if cosine > best.1 {
                best = (c, cosine);
            }
        }
        want.push((best.0, best.1, text));
    }
    want.sort_by_key(|(cluster, _, _)| *cluster);
    let mut counted = [0u64; 3];
    for (i, (cluster, cosine, text)) in want.iter().enumerate() {
        counted[*cluster] += 1;
        let mut row = vec![head.tags().label(Tag(*cluster as u16)).to_owned(), three(*cosine)];
        row.extend(text.split_whitespace().map(str::to_owned));
        assert_eq!(lines[3 + i].split_whitespace().collect::<Vec<_>>(), row, "row {i} of\n{out}");
    }
    // The rows of each cluster are the trainer's own counts.
    assert_eq!(counted, theirs.cluster_counts(), "{out}");
    let [a, b, c] = theirs.cluster_counts() else { panic!("three clusters") };
    assert_eq!(lines[13], format!("clusters of {a}, {b} and {c} texts, mean cosine {}", three(theirs.mean_cosine())));

    // The seeds 1 to 5, each trained here.
    let means: Vec<f64> = (1..=5).map(|seed| trained(width, &flat, seed).mean_cosine()).collect();
    let best = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let first = means.iter().position(|m| best - m <= 1e-9).unwrap() + 1;
    let reached = means.iter().filter(|m| best - *m <= 1e-9).count();
    let seeds = if reached == 1 { "seed" } else { "seeds" };
    assert_eq!(
        lines[14],
        format!(
            "seeds 1 to 5: the best mean cosine is {}, first at seed {first}, reached by {reached} {seeds}",
            three(best)
        )
    );

    // No restarts: no seeds line.
    let mut once = vec![("server", at.as_str()), ("model", "tiny-bert"), ("seed", "2"), ("restarts", "0")];
    once.extend(TEXTS.map(|text| ("text", text)));
    let alone = kmeans::run(&Settings::of(&once)).await.unwrap();
    assert_eq!(alone, out.lines().take(14).map(|line| format!("{line}\n")).collect::<String>(), "{alone}");
    // A refusal is the server's own words.
    let unknown = Settings::of(&[("server", &at), ("model", "nobody"), ("k", "1"), ("text", "A ship.")]);
    let why = kmeans::run(&unknown).await.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn kmeans_refuses_what_its_block_refuses_before_it_calls() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| kmeans::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    let texts = [("text", "A ship."), ("text", "A train."), ("text", "A bet.")];
    let with = |more: &[(&'static str, &'static str)]| {
        let mut pairs = vec![nowhere];
        pairs.extend(texts);
        pairs.extend(more);
        pairs
    };
    assert_eq!(
        refused(&with(&[("k", "three")])).await,
        "--k `three` is not a whole number: k is how many clusters, 1 or more"
    );
    assert_eq!(
        refused(&with(&[("k", "-1")])).await,
        "--k `-1` is not a whole number: k is how many clusters, 1 or more"
    );
    assert_eq!(refused(&with(&[("k", "0")])).await, "--k `0` asks for no clusters: k is how many clusters, 1 or more");
    assert_eq!(
        refused(&with(&[("seed", "1.5")])).await,
        "--seed `1.5` is not a whole number: the seed is a whole number, 0 or more"
    );
    assert_eq!(
        refused(&with(&[("restarts", "many")])).await,
        "--restarts `many` is not a whole number: restarts is how many seeds to compare, 0 for none"
    );
    assert_eq!(refused(&[nowhere, ("k", "2")]).await, "the block has no text: give one or more --text 'sentence'");
    assert_eq!(
        refused(&with(&[("k", "4")])).await,
        "3 texts cannot fill 4 clusters: give at least as many texts as clusters, or a smaller --k"
    );
    // The default k of 3 needs three texts.
    assert_eq!(
        refused(&[nowhere, ("text", "A ship.")]).await,
        "1 text cannot fill 3 clusters: give at least as many texts as clusters, or a smaller --k"
    );
    let why = refused(&with(&[("centres", "3")])).await;
    assert_eq!(
        why,
        "--centres is not a setting of this block: it takes --k, --model, --restarts, --seed, --text, --server"
    );
    assert_eq!(refused(&with(&[("k", "2"), ("k", "3")])).await, "--k is given twice: this block takes it once");
}

#[test]
fn the_clusters_line_names_one_two_or_three_clusters() {
    assert_eq!(kmeans::clusters_line(&[24], 0.5816), "1 cluster of 24 texts, mean cosine 0.582\n");
    assert_eq!(kmeans::clusters_line(&[1], 1.0), "1 cluster of 1 text, mean cosine 1.000\n");
    assert_eq!(kmeans::clusters_line(&[10, 14], 0.4), "clusters of 10 and 14 texts, mean cosine 0.400\n");
    assert_eq!(kmeans::clusters_line(&[9, 7, 8], 0.5816), "clusters of 9, 7 and 8 texts, mean cosine 0.582\n");
}

#[test]
fn the_seeds_line_counts_the_seeds_within_a_billionth_of_the_best() {
    // The lesson's shape: one seed of fifty reaches the best.
    let mut means = vec![0.5816; 50];
    means[45] = 0.5859;
    assert_eq!(
        kmeans::seeds_line(&means),
        "seeds 1 to 50: the best mean cosine is 0.586, first at seed 46, reached by 1 seed\n"
    );
    // Seeds that find the same clusters by another start count together.
    let means = [0.4, 0.7, 0.7 - 1e-12, 0.6, 0.7 - 1e-6];
    assert_eq!(
        kmeans::seeds_line(&means),
        "seeds 1 to 5: the best mean cosine is 0.700, first at seed 2, reached by 2 seeds\n"
    );
    assert_eq!(
        kmeans::seeds_line(&[0.25]),
        "seeds 1 to 1: the best mean cosine is 0.250, first at seed 1, reached by 1 seed\n"
    );
}

#[test]
fn the_table_lines_up_whatever_the_clusters_are_called() {
    // The lesson's own rows.
    let rows = [
        ("cell_0", 0.612, "The steamer Mongolia crossed the Red Sea to Aden."),
        ("cell_1", 0.701, "The train left Bombay station at eight in the evening."),
    ];
    assert_eq!(
        kmeans::table(&rows),
        "cluster  cosine  text\n\
         cell_0    0.612  The steamer Mongolia crossed the Red Sea to Aden.\n\
         cell_1    0.701  The train left Bombay station at eight in the evening.\n"
    );
    // A long name widens its column; a short one keeps the heading's width;
    // letters count as one, and a negative cosine keeps to its column.
    let rows = [("Überseedampfer", -0.05, "Le bateau part."), ("ox", 0.4, "Le train part.")];
    assert_eq!(
        kmeans::table(&rows),
        "cluster         cosine  text\n\
         Überseedampfer  -0.050  Le bateau part.\n\
         ox               0.400  Le train part.\n"
    );
    let rows = [("c", -0.123456, "x")];
    assert_eq!(kmeans::table(&rows), "cluster  cosine  text\nc        -0.123  x\n");
}

/// An answer with a vector count that is not the text count is refused,
/// not misread.
#[test]
fn kmeans_refuses_an_answer_with_the_wrong_number_of_vectors() {
    use turbo_client::proto::ModelInferResponse;
    use turbo_client::proto::model_infer_response::InferOutputTensor;
    let output =
        InferOutputTensor { name: "vectors".into(), datatype: "FP32".into(), shape: vec![3, 2], ..Default::default() };
    let raw: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0, 0.6, 0.8].iter().flat_map(|x| x.to_le_bytes()).collect();
    let answer =
        ModelInferResponse { outputs: vec![output], raw_output_contents: vec![raw.into()], ..Default::default() };
    assert_eq!(kmeans::numbers(&answer, 3), Ok((2, vec![1.0, 0.0, 0.0, 1.0, 0.6, 0.8])));
    assert_eq!(
        kmeans::numbers(&answer, 4).unwrap_err(),
        "expected one vector per text, received 3 vectors for 4 texts"
    );
}

/// The program's trainer is the library's, with the trainer's own 25
/// iterations: the same vectors give the same centroids.
#[test]
fn kmeans_trains_with_the_library_as_this_test_does() {
    let flat = [1.0f32, 0.1, 0.9, 0.2, 0.0, 1.0, 0.1, 0.9, -1.0, 0.0];
    let ours = kmeans::train("tiny-bert", 2, &flat, 3, 7).unwrap();
    let theirs = trained(2, &flat, 7);
    assert_eq!(ours.to_bytes(), theirs.to_bytes());
    assert_eq!(ours.cluster_counts(), theirs.cluster_counts());
    assert_eq!(ours.label_centroids().tags().labels().join(" "), "cell_0 cell_1 cell_2");
    assert_eq!(ours.label_centroids().tags().name, "cells");
}
