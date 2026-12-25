//! The run block `tiers` as a program: two sentences through
//! `ModelInfer` on several served names, most often copies of one model
//! that compute in different types or on different devices. It prints how
//! far each copy's vector is from the first one's, as a cosine and as an
//! angle.

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_manual_examples::book::{floats, one_line, table};
use turbo_manual_examples::copies::{Apart, Served, apart, copies, degrees_of, described, texts_request, timed};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 4] = ["device", "models", "other", "text"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
    let first = one_line(settings.one("text").ok_or("there is no first sentence: give --text 'sentence'")?);
    let second = one_line(settings.one("other").ok_or("there is no second sentence: give --other 'sentence'")?);
    let copies = copies(settings).await?;

    // The same request to every copy but for the name in it: nothing
    // else says which device or which type a call runs with. How long
    // one call takes says little, so that is left to the program trips.
    let mut client = GrpcInferenceServiceClient::connect(settings.server()).await?;
    let mut vectors = Vec::new();
    for copy in &copies {
        let request = texts_request(&copy.name, &[&first, &second]);
        let send = async || client.model_infer(request.clone()).await.map(|answer| answer.into_inner());
        let (answer, _) = timed(send).await?;
        vectors.push(floats(&answer, 2)?);
    }
    Ok(format!("{}\n{}", described(&copies), report(&copies, &vectors)?))
}

/// Two tables: each copy's vector for the first sentence against the
/// first copy's, and the two sentences against each other in each copy.
/// `vectors` has the vectors of the two sentences for every copy.
pub fn report(copies: &[Served], vectors: &[Vec<Vec<f32>>]) -> Result<String, String> {
    let mut near = Vec::new();
    let mut far = Vec::new();
    for (copy, two) in copies.iter().zip(vectors) {
        let from_first =
            apart(&vectors[0][0], &two[0]).map_err(|why| format!("{} and {}: {why}", copies[0].name, copy.name))?;
        let of_two = apart(&two[0], &two[1]).map_err(|why| format!("{}: {why}", copy.name))?;
        let row = |a: Apart| vec![copy.name.clone(), format!("{:.6}", a.cosine), degrees_of(a.degrees)];
        near.push(row(from_first));
        far.push(row(of_two));
    }
    let headings = ["copy", "cosine", "angle"];
    Ok(format!(
        "The first sentence, each copy against {}\n{}\nThe second sentence against the first, both from the same copy\n{}",
        copies[0].name,
        table(&headings, &near, 0),
        table(&headings, &far, 0),
    ))
}
