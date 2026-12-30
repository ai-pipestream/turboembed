//! The `nearest` example, run against a real server in this process and
//! held to the same vectors fetched through the client library, with the
//! cosines worked again here, and its ranking, its zeros and its
//! refusals checked by hand.

use std::path::Path;

use turbo_client::{RemoteClient, RemoteEndpointConfig};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/nearest.rs"]
mod nearest;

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

const QUERY: &str = "A tall, well-dressed gentleman with fine manners and a calm face.";

const TEXTS: [&str; 5] = [
    "Passepartout is a cheerful French servant with tousled brown hair.",
    "Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.",
    "The Mongolia is an iron steamer of 2,800 tons.",
    "A tax collector is travelling to his post at Goa.",
    "Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.",
];

/// The cosine of two f32 vectors, worked in f64 without scaling either
/// first: the dot product over the product of the lengths.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let length = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (length(a) * length(b))
}

#[tokio::test]
async fn nearest_ranks_the_texts_by_the_cosines_of_the_same_vectors() {
    let (server, at) = served().await;
    let mut pairs = vec![("server", at.as_str()), ("query", QUERY)];
    pairs.extend(TEXTS.map(|text| ("text", text)));
    let out = nearest::run(&Settings::of(&pairs)).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    // No model named: the first embedding model the server serves.
    assert_eq!(lines[0], "tiny-bert: 1 query and 5 texts, vectors of 32 numbers", "{out}");
    assert_eq!((lines[1], lines[2]), ("", "rank  cosine  angle  text"), "{out}");
    assert!(out.ends_with('\n') && lines.len() == 3 + TEXTS.len(), "{out}");

    // The same vectors by the client library's own call, the query first.
    let client = RemoteClient::new(RemoteEndpointConfig::new(at.clone()));
    let sentences: Vec<&str> = std::iter::once(QUERY).chain(TEXTS).collect();
    let (flat, width) = client.embed_texts("tiny-bert", &sentences, None, None, None).await.unwrap();
    let vectors: Vec<&[f32]> = flat.chunks(width).collect();
    let mut want: Vec<(f64, usize)> = (0..TEXTS.len()).map(|i| (cosine(vectors[0], vectors[1 + i]), i)).collect();
    // Nearest first; of two the same, the earlier text.
    want.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    for (rank, (c, i)) in want.iter().enumerate() {
        let angle = c.clamp(-1.0, 1.0).acos().to_degrees();
        let row = format!("{:>4}  {c:>6.3}  {angle:>5.1}  {}", rank + 1, TEXTS[*i]);
        assert_eq!(lines[3 + rank], row, "rank {} of\n{out}", rank + 1);
    }
    // The same sentence twice is the same vector, so the same cosine.
    let twice: Vec<&str> = lines[3..].iter().filter(|line| line.ends_with(TEXTS[1])).map(|line| &line[4..]).collect();
    assert_eq!(twice.len(), 2, "{out}");
    assert_eq!(twice[0], twice[1], "{out}");

    // One text, and the model the block names.
    let one = Settings::of(&[("server", &at), ("model", "tiny-bert"), ("query", QUERY), ("text", TEXTS[0])]);
    let alone = nearest::run(&one).await.unwrap();
    assert!(alone.starts_with("tiny-bert: 1 query and 1 text, vectors of 32 numbers\n\n"), "{alone}");
    assert_eq!(alone.lines().count(), 4, "{alone}");
    // A refusal is the server's own words.
    let unknown = Settings::of(&[("server", &at), ("model", "nobody"), ("query", QUERY), ("text", TEXTS[0])]);
    let why = nearest::run(&unknown).await.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
}

#[tokio::test]
async fn nearest_refuses_what_its_block_refuses_before_it_calls() {
    // No server is at this address, and none is asked.
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| nearest::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    assert_eq!(refused(&[nowhere, ("text", "A ship.")]).await, "the block has no query: give one --query 'sentence'");
    assert_eq!(
        refused(&[nowhere, ("query", "A boat."), ("query", "A raft."), ("text", "A ship.")]).await,
        "--query is given twice: this block takes it once"
    );
    assert_eq!(
        refused(&[nowhere, ("query", "A boat.")]).await,
        "the block has no text: give one or more --text 'sentence'"
    );
    assert_eq!(
        refused(&[nowhere, ("query", "A boat."), ("text", "A ship."), ("texts", "A raft.")]).await,
        "--texts is not a setting of this block: it takes --model, --query, --text, --server"
    );
}

#[test]
fn the_ranking_is_nearest_first_and_a_tie_keeps_the_earlier_text_first() {
    assert_eq!(nearest::ranking(&[0.5, 0.9, 0.5, 0.9, -0.2]), [1, 3, 0, 2, 4]);
    assert_eq!(nearest::ranking(&[0.0, 0.0, 0.0]), [0, 1, 2]);
    assert_eq!(nearest::ranking(&[-0.3, 0.1]), [1, 0]);
    assert!(nearest::ranking(&[]).is_empty());
    let table = nearest::table(&["first", "second", "third"], &[0.25, 0.75, 0.25]);
    assert_eq!(
        table,
        "rank  cosine  angle  text\n   1   0.750   41.4  second\n   2   0.250   75.5  first\n   3   0.250   75.5  third\n"
    );
}

/// A model may answer zeros for a text with nothing in it to embed. Its
/// cosine is 0 and its angle 90 degrees, as the page draws it: never NaN.
#[test]
fn a_vector_of_zeros_has_cosine_zero_and_an_angle_of_ninety() {
    let zeros = nearest::unit(&[0.0, 0.0, 0.0]);
    assert_eq!(zeros, [0.0, 0.0, 0.0]);
    let query = nearest::unit(&[3.0, 0.0, 4.0]);
    assert_eq!(query, [0.6, 0.0, 0.8]);
    let c = nearest::dot(&query, &zeros);
    assert_eq!((c, nearest::degrees(c)), (0.0, 90.0));
    assert_eq!(nearest::dot(&zeros, &zeros), 0.0);
    // Ranked among the others where its 0 falls, printed as 0.000 and 90.0.
    let table = nearest::table(&["nothing", "near", "away"], &[c, 0.5, -0.5]);
    assert_eq!(
        table,
        "rank  cosine  angle  text\n   1   0.500   60.0  near\n   2   0.000   90.0  nothing\n   3  -0.500  120.0  away\n"
    );
}

#[test]
fn the_angle_is_held_to_a_cosine_between_minus_one_and_one() {
    assert_eq!(nearest::degrees(1.0 + 1e-12), 0.0);
    assert_eq!(nearest::degrees(-1.0 - 1e-12), 180.0);
    assert_eq!(format!("{:.1}", nearest::degrees(0.5)), "60.0");
    // Scaling to length 1 does not depend on the length.
    let (a, b) = (nearest::unit(&[1.0, 1.0]), nearest::unit(&[5.0, 5.0]));
    assert!((nearest::dot(&a, &b) - 1.0).abs() < 1e-12);
}

#[test]
fn nearest_refuses_an_answer_with_the_wrong_number_of_vectors() {
    use turbo_client::proto::ModelInferResponse;
    use turbo_client::proto::model_infer_response::InferOutputTensor;
    let output =
        InferOutputTensor { name: "vectors".into(), datatype: "FP32".into(), shape: vec![2, 2], ..Default::default() };
    let raw: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let answer =
        ModelInferResponse { outputs: vec![output], raw_output_contents: vec![raw.into()], ..Default::default() };
    assert_eq!(nearest::numbers(&answer, 2), Ok((2, vec![1.0, 0.0, 0.0, 1.0])));
    assert_eq!(
        nearest::numbers(&answer, 3).unwrap_err(),
        "expected one vector per sentence, received 2 vectors for 3 sentences"
    );
    let half = InferOutputTensor { datatype: "FP16".into(), ..answer.outputs[0].clone() };
    let half = ModelInferResponse { outputs: vec![half], ..answer.clone() };
    assert_eq!(
        nearest::numbers(&half, 2).unwrap_err(),
        "the answer's output is `vectors` of FP16: this program reads `vectors` of FP32"
    );
}

/// A cosine that rounds to zero prints `0.000`, as the page prints it.
#[test]
fn a_cosine_that_rounds_to_zero_prints_without_a_minus_sign() {
    assert_eq!(nearest::f3(-0.0002), "0.000");
    assert_eq!(nearest::f3(-0.0), "0.000");
    assert_eq!(nearest::f3(-0.0005001), "-0.001");
    assert_eq!(nearest::f3(-0.076), "-0.076");
    let table = nearest::table(&["above", "below"], &[0.0003, -0.0003]);
    assert_eq!(table, "rank  cosine  angle  text\n   1   0.000   90.0  above\n   2   0.000   90.0  below\n");
}
