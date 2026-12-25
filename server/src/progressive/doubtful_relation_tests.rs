//! The zero-shot relation step takes the names that the place-name step
//! doubts for no mentions, and takes every entity of another step.

use tokio_stream::StreamExt as _;
use turbo_analysis::Document;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::Entities;
use turbo_geo::PLACE_SCORE;
use turbo_relation::Relations;

use super::PLACES;
use super::busy_step_tests::{relations_of, serve};
use super::steps::least_entity_score;
use crate::metrics::package_tests::gliner2;
use crate::proto::result::analysis_service_client::AnalysisServiceClient;
use crate::proto::result::analyze_progressive_event::Event;
use crate::results::document::codecs;

/// The least score is that of the default entities: with a model's there, the
/// place-name step writes an instance of its own and the model's scores
/// have another meaning.
#[test]
fn the_least_score_is_for_the_default_entities_of_the_steps_with_doubts() {
    let doc = Document::new("Lady Warwick took the train to Paris.");
    let steps = ["turbo-tokenize:uax29-untyped", "turbo-geo:names"];
    assert_eq!(least_entity_score(&doc, &steps, ""), PLACE_SCORE);
    assert_eq!(least_entity_score(&doc, &steps, PLACES), 0.0);
    assert_eq!(least_entity_score(&doc, &steps[..1], ""), 0.0);
    // The country step passes on names of a stored graph too.
    assert_eq!(least_entity_score(&doc, &["turbo-geo:countries"], ""), PLACE_SCORE);
    assert_eq!(least_entity_score(&doc, &["turbo-geo:countries"], "countries"), 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_doubtful_name_is_in_no_zero_shot_relation() {
    let server = serve(gliner2::package_with_core()).await;
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let mut request = relations_of("model");
    // Warwick is a person here, Boston starts the name of a newspaper, and
    // the person and the newspaper are entities as well.
    request.text = "Lady Warwick took the Boston Globe from Paris to Berlin and Oslo.".into();
    // Every pair of mentions is a relation.
    request.relations.as_mut().unwrap().threshold = Some(0.0);
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let mut graph = None;
    while let Some(event) = stream.next().await {
        if let Some(Event::Complete(complete)) = event.unwrap().event {
            graph = Some(complete.graph);
        }
    }
    let doc = import(&DocumentGraph::from_bytes(&graph.expect("a complete event")).unwrap(), codecs()).unwrap();
    let scores = &doc.get::<Entities>().unwrap().score;
    assert_eq!(
        scores.iter().map(|&s| s < PLACE_SCORE).collect::<Vec<_>>(),
        [true, true, true, true, false, false, false]
    );
    let relations = doc.get::<Relations>().expect("the relations");
    let mut pairs: Vec<(usize, usize)> =
        relations.subject.iter().zip(&relations.object).map(|(s, o)| (s.get(), o.get())).collect();
    pairs.sort_unstable();
    assert_eq!(pairs, [(4, 5), (4, 6), (5, 4), (5, 6), (6, 4), (6, 5)]);
    server.stop().await;
}
