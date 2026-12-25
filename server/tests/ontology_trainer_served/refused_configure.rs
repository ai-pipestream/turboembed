//! A refused `ConfigureOntologyEvidence` call changes nothing.

use tonic::Code;
use tonic::transport::Channel;
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::ontology::turbo_ontology_trainer_service_client::TurboOntologyTrainerServiceClient;
use turbo_kserve::proto::ontology::{
    ConfigureOntologyEvidenceRequest, GetVocabularyEvidenceStatusRequest, PiiFilterConfig, VocabularyEvidenceStatus,
};

use super::common::refusal;
use super::round2_regressions::start_trainer_node;

async fn status(client: &mut TurboOntologyTrainerServiceClient<Channel>) -> VocabularyEvidenceStatus {
    let reply = client.get_vocabulary_evidence_status(GetVocabularyEvidenceStatusRequest {}).await;
    reply.unwrap().into_inner().status.expect("a status")
}

/// The call once set the PII filter and only then refused a blank language. A
/// caller told `INVALID_ARGUMENT` had still turned the filter off, and every
/// later document was captured without it.
#[tokio::test]
async fn a_configure_call_refused_for_its_language_leaves_the_pii_filter_on() {
    let (_dir, _srv, _uri, _analysis, mut ontology) = start_trainer_node("refused-configure").await;
    let before = status(&mut ontology).await;
    assert!(before.pii_filter.as_ref().is_some_and(|f| f.enabled), "the filter starts on: {before:?}");

    let filter_off = || PiiFilterConfig {
        enabled: false,
        global_permission_ref: Some("consent-all".into()),
        allowed_kinds: Vec::new(),
    };
    let refused = ontology
        .configure_ontology_evidence(ConfigureOntologyEvidenceRequest {
            pii_filter: Some(filter_off()),
            default_language: Some("  ".into()),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(refusal(&refused), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT));
    assert!(refused.message().contains("default_language"), "{}", refused.message());
    assert_eq!(status(&mut ontology).await, before, "a refused call changes nothing");

    // The filter in that call was a valid one: with a language that can be read, it is applied.
    let applied = ontology
        .configure_ontology_evidence(ConfigureOntologyEvidenceRequest {
            pii_filter: Some(filter_off()),
            default_language: Some("de".into()),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .status
        .expect("a status");
    assert!(applied.pii_filter.is_some_and(|f| !f.enabled), "the accepted call turns the filter off");
}
