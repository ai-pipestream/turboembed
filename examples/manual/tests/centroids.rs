//! The `centroids` example, run against a real server in this process
//! and held to the library's own centroids and scoring, and its
//! arithmetic, its tables and its refusals checked by hand.

use std::path::Path;

use turbo_analysis::ModelRef;
use turbo_analysis_embed::{CentroidNorm, LabelCentroids, centroid};
use turbo_client::{RemoteClient, RemoteEndpointConfig};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/centroids.rs"]
mod centroids;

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

const EXAMPLES: [&str; 8] = [
    "sea: The steamer Mongolia crossed the Red Sea.",
    "rail: The train ran across the prairie to Omaha.",
    "money: Phileas Fogg wagered twenty thousand pounds.",
    "sea: A typhoon caught the Tankadere off the coast of China.",
    "rail: The line stopped at the edge of the jungle.",
    "money: The banknotes were packed in a carpet bag.",
    "sea: The Henrietta burned her own masts to reach Liverpool.",
    "money: The Bank of England was robbed of fifty-five thousand pounds.",
];

const TEXTS: [&str; 3] = [
    "Waves broke over the deck all night.",
    "The train was attacked near Fort Kearney.",
    "A reward was offered for the thief.",
];

#[tokio::test]
async fn centroids_prints_what_the_library_computes_from_the_same_vectors() {
    let (server, at) = served().await;
    let mut pairs = vec![("server", at.as_str())];
    pairs.extend(EXAMPLES.map(|line| ("example", line)));
    pairs.extend(TEXTS.map(|text| ("text", text)));
    let out = centroids::run(&Settings::of(&pairs)).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    // No model named: the first embedding model the server serves.
    assert_eq!(lines[0], "tiny-bert: 8 examples under 3 labels, 3 texts, vectors of 32 numbers", "{out}");
    assert_eq!((lines[1], lines[6]), ("", ""), "{out}");
    assert_eq!(lines[2], "label  examples  length", "{out}");
    assert_eq!(lines[7], "  sea   rail  money  probability  label  text", "{out}");
    assert!(out.ends_with('\n') && lines.len() == 11, "{out}");

    // The same vectors by the client library's own call, in the same order.
    let client = RemoteClient::new(RemoteEndpointConfig::new(at.clone()));
    let split: Vec<(&str, &str)> = EXAMPLES.iter().map(|line| centroids::example(line).unwrap()).collect();
    let sentences: Vec<&str> = split.iter().map(|(_, sentence)| *sentence).chain(TEXTS).collect();
    let (flat, width) = client.embed_texts("tiny-bert", &sentences, None, None, None).await.unwrap();
    let vectors: Vec<&[f32]> = flat.chunks(width).collect();
    let labels = ["sea", "rail", "money"];
    let own = |label: &str| -> Vec<&[f32]> {
        split.iter().zip(&vectors).filter(|((l, _), _)| *l == label).map(|(_, v)| *v).collect()
    };
    let three = |x: f64| format!("{x:.3}");

    // The first table: each label, its example count, and the length of
    // its plain average by the library's `centroid`.
    for (i, label) in labels.iter().enumerate() {
        let plain = centroid(&own(label), CentroidNorm::None).unwrap().unwrap();
        let length = plain.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        let row: Vec<&str> = lines[3 + i].split_whitespace().collect();
        assert_eq!(row, [*label, &own(label).len().to_string(), &three(length)], "{out}");
    }

    // The second table: the library's L2 centroids at temperature 0.1.
    let examples: Vec<(&str, Vec<&[f32]>)> = labels.iter().map(|label| (*label, own(label))).collect();
    let examples: Vec<(&str, &[&[f32]])> = examples.iter().map(|(label, v)| (*label, v.as_slice())).collect();
    let model = ModelRef { id: "tiny-bert".into(), revision: String::new(), sha256: String::new() };
    let head = LabelCentroids::from_vector_examples(model, width as u32, "centroids", &examples, CentroidNorm::L2, 0.1)
        .unwrap();
    for (i, text) in TEXTS.iter().enumerate() {
        let vector = vectors[EXAMPLES.len() + i];
        let mut cosines = [0.0f64; 3];
        head.dot_scores(vector, &mut cosines).unwrap();
        let mut probs = [0.0f64; 3];
        let (tag, probability) = head.score_single_label(vector, &mut probs).unwrap();
        let mut want: Vec<String> = cosines.iter().map(|c| three(*c)).collect();
        want.push(three(probability));
        want.push(head.tags().label(tag).to_owned());
        want.extend(text.split_whitespace().map(str::to_owned));
        let row: Vec<&str> = lines[8 + i].split_whitespace().collect();
        assert_eq!(row, want, "row {i} of\n{out}");
    }

    // No texts: the first line and the first table only.
    let fewer = Settings::of(&[("server", &at), ("example", "sea: A ship."), ("model", "tiny-bert")]);
    let alone = centroids::run(&fewer).await.unwrap();
    assert!(alone.starts_with("tiny-bert: 1 example under 1 label, 0 texts, vectors of 32 numbers\n\n"), "{alone}");
    assert_eq!(alone.lines().count(), 4, "{alone}");
    // A refusal is the server's own words.
    let unknown = Settings::of(&[("server", &at), ("model", "nobody"), ("example", "sea: A ship.")]);
    let why = centroids::run(&unknown).await.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
}

#[test]
fn the_mean_is_taken_per_dimension_and_its_length_is_pythagoras() {
    let mean = centroids::mean(&[&[3.0, 0.0], &[3.0, 8.0]]);
    assert_eq!(mean, [3.0, 4.0]);
    assert_eq!(centroids::length(&mean), 5.0);
    // Two vectors of length 1 at a right angle average to length 0.707.
    let (length, normalized) = centroids::centroid("sea", &[&[1.0, 0.0], &[0.0, 1.0]]).unwrap();
    assert_eq!(format!("{length:.3}"), "0.707");
    assert!((centroids::length(&normalized) - 1.0).abs() < 1e-12);
    assert!((centroids::dot(&[1.0, 0.0], &normalized) - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    assert_eq!(centroids::dot(&[2.0, -1.0], &[0.5, 3.0]), -2.0);
}

#[test]
fn a_tie_survives_normalizing_the_input_rows() {
    let mut rows = [1., 0., 7., 24., 32., 24.];
    centroids::directions(&mut rows, 2, 2).unwrap();
    let (_, sea) = centroids::centroid("sea", &[&rows[..2]]).unwrap();
    let (_, rail) = centroids::centroid("rail", &[&rows[2..4]]).unwrap();
    let scores = [centroids::dot(&rows[4..], &sea), centroids::dot(&rows[4..], &rail)];
    assert_eq!(scores, [0.8, 0.8]);
    assert_eq!(centroids::winner(&scores), (0, 0.5));
}

#[test]
fn scale_every_input_and_identify_missing_directions() {
    let mut inputs = [3., 4., 0., -2., 9., 0.];
    centroids::directions(&mut inputs, 2, 2).unwrap();
    assert_eq!(inputs, [0.6, 0.8, 0., -1., 1., 0.]);
    for bad in [0., f64::NAN, f64::INFINITY] {
        let mut rows = [1., 0., bad, 0., 0., 1.];
        assert!(centroids::directions(&mut rows, 2, 2).unwrap_err().contains("example 2"));
        assert!(centroids::directions(&mut rows, 2, 1).unwrap_err().contains("new sentence 1"));
    }
}

/// A model may answer zeros for a text with nothing in it to embed. A
/// label whose examples average to zeros is refused by name, never NaN.
#[test]
fn a_label_whose_average_is_zeros_is_refused_by_name() {
    let why = centroids::centroid("sea", &[&[0.0, 0.0], &[0.0, 0.0]]).unwrap_err();
    assert_eq!(
        why,
        "the examples of `sea` average to a vector of length 0: give `sea` a sentence the model has words for"
    );
    // Two examples that point opposite ways cancel out as well.
    assert!(centroids::centroid("rail", &[&[1.0, 0.0], &[-1.0, 0.0]]).unwrap_err().contains("`rail`"));
    // One zero example among others only shortens the average.
    let (length, _) = centroids::centroid("money", &[&[0.0, 0.0], &[0.0, 1.0]]).unwrap();
    assert_eq!(length, 0.5);
}

#[test]
fn the_probability_is_a_softmax_at_temperature_a_tenth_and_a_tie_goes_first() {
    assert_eq!(centroids::TEMPERATURE, 0.1);
    // The lesson's published numbers.
    let (best, probability) = centroids::winner(&[0.319, 0.126, 0.142]);
    assert_eq!((best, format!("{probability:.3}")), (0, "0.760".to_owned()));
    let (best, probability) = centroids::winner(&[0.126, 0.142, 0.319]);
    assert_eq!((best, format!("{probability:.3}")), (2, "0.760".to_owned()));
    let (best, probability) = centroids::winner(&[0.2, 0.5, 0.5]);
    assert_eq!(best, 1);
    assert!((probability - 1.0 / (2.0 + (-3.0f64).exp())).abs() < 1e-12, "{probability}");
    assert_eq!(centroids::winner(&[0.4, 0.4]), (0, 0.5));
    let tied = centroids::text_table(&["sea", "rail"], &[("boats", vec![1.0, 1.0])]);
    assert!(tied.lines().any(|line| line.split_whitespace().eq(["1.000", "1.000", "0.500", "sea", "boats"])));
    assert!(tied.contains("An exact tie goes to the first of the tied labels"));
    assert_eq!(centroids::winner(&[0.9]), (0, 1.0));
    // Far apart cosines do not overflow: the winner takes all.
    assert_eq!(centroids::winner(&[-1.0, 1.0]).0, 1);
    assert!(centroids::winner(&[-1.0, 1.0]).1 > 0.999_999);
}

#[test]
fn the_tables_line_up_whatever_the_labels_are() {
    // The lesson's own rows, given its cosines.
    let labels = ["sea", "rail", "money"];
    let table = centroids::label_table(&labels, &[4, 4, 4], &[0.674, 0.687, 0.714]);
    assert_eq!(
        table,
        "label  examples  length\nsea           4   0.674\nrail          4   0.687\nmoney         4   0.714\n"
    );
    let rows = [
        // The model's cosines carry more digits than are printed, and the
        // probability is worked from them: 0.320, 0.197, 0.036 alone give 0.740.
        ("Waves broke over the deck all night.", vec![0.3196, 0.1974, 0.0358]),
        ("The train was attacked near Fort Kearney.", vec![0.1344, 0.3207, 0.0975]),
    ];
    let text = centroids::text_table(&labels, &rows);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "  sea   rail  money  probability  label  text");
    assert_eq!(lines[1], "0.320  0.197  0.036        0.739  sea    Waves broke over the deck all night.");
    assert_eq!(lines[2], "0.134  0.321  0.098        0.792  rail   The train was attacked near Fort Kearney.");
    // A long label widens its columns; a short one keeps the numbers' width;
    // a negative cosine widens its column by its sign; letters count as one.
    let labels = ["Überseedampfer", "ox", "chemin de fer"];
    let table = centroids::label_table(&labels, &[2, 1, 12], &[0.5, 1.0, 0.25]);
    assert_eq!(
        table,
        "label           examples  length\n\
         Überseedampfer         2   0.500\n\
         ox                     1   1.000\n\
         chemin de fer         12   0.250\n"
    );
    let text = centroids::text_table(&labels, &[("Le train part.", vec![0.1, -0.05, 0.4])]);
    assert_eq!(
        text,
        "Überseedampfer      ox  chemin de fer  probability  label           text\n\
         \x20        0.100  -0.050          0.400        0.943  chemin de fer   Le train part.\n"
    );
}

#[test]
fn an_example_is_a_label_and_a_sentence_split_at_the_first_colon() {
    assert_eq!(centroids::example("sea: A ship."), Ok(("sea", "A ship.")));
    assert_eq!(centroids::example("  sea  :  A ship: the Mongolia.  "), Ok(("sea", "A ship: the Mongolia.")));
    let form = "an example is `label: sentence`";
    assert_eq!(centroids::example("no colon here"), Err(format!("`no colon here` has no colon: {form}")));
    assert_eq!(centroids::example(": sentence"), Err(format!("`: sentence` has no label before its colon: {form}")));
    assert_eq!(centroids::example("sea:   "), Err(format!("`sea:   ` has no sentence after its colon: {form}")));
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn centroids_refuses_what_its_block_refuses_before_it_calls() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| centroids::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    assert_eq!(
        refused(&[nowhere, ("text", "A ship.")]).await,
        "the block has no example: give one or more --example 'label: sentence'"
    );
    let form = "an example is `label: sentence`";
    for (line, said) in [
        ("no colon here", "has no colon"),
        (": sentence", "has no label before its colon"),
        ("sea:   ", "has no sentence after its colon"),
    ] {
        let why = refused(&[nowhere, ("example", "sea: A ship."), ("example", line)]).await;
        assert_eq!(why, format!("`{line}` {said}: {form}"));
    }
    let why = refused(&[nowhere, ("example", "sea: A ship."), ("exmaple", "rail: A train.")]).await;
    assert_eq!(why, "--exmaple is not a setting of this block: it takes --example, --model, --text, --server");
    let twice = [nowhere, ("example", "sea: A ship."), ("model", "a"), ("model", "b")];
    assert_eq!(refused(&twice).await, "--model is given twice: this block takes it once");
}

/// An answer with a vector count that is not examples and texts together
/// is refused, not misread.
#[test]
fn centroids_refuses_an_answer_with_the_wrong_number_of_vectors() {
    use turbo_client::proto::ModelInferResponse;
    use turbo_client::proto::model_infer_response::InferOutputTensor;
    let output =
        InferOutputTensor { name: "vectors".into(), datatype: "FP32".into(), shape: vec![3, 2], ..Default::default() };
    let raw: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0, 0.6, 0.8].iter().flat_map(|x| x.to_le_bytes()).collect();
    let answer =
        ModelInferResponse { outputs: vec![output], raw_output_contents: vec![raw.into()], ..Default::default() };
    assert_eq!(centroids::numbers(&answer, 2, 1), Ok((2, vec![1.0, 0.0, 0.0, 1.0, 0.6, 0.8])));
    assert_eq!(
        centroids::numbers(&answer, 2, 2).unwrap_err(),
        "expected one vector per sentence, received 3 vectors for 2 examples and 2 texts"
    );
    let empty = ModelInferResponse::default();
    assert_eq!(centroids::numbers(&empty, 1, 0).unwrap_err(), "the answer holds 0 outputs, and this program reads one");
}
