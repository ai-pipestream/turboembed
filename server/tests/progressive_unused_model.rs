//! A model named in a progressive request whose steps read none
//! (`#2906`): a name that is not served is not found, and a served model
//! the steps cannot use is an invalid argument naming the `model` field.

#![cfg(feature = "full")]

use crate::common;

use common::*;
use tonic::{Code, Status};
use turbo_kserve::api::{TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use turbo_kserve::proto::result::*;

/// The refusal of a request for `text` with a profile or a step list
/// and a model name.
async fn refusal(client: &mut Analysis, profile: &str, steps: &[&str], model: &str) -> Status {
    let req = AnalyzePipelineRequest {
        doc_id: "d1".into(),
        text: "Hello there.".into(),
        offsets: OffsetMode::Utf8 as i32,
        profile: profile.into(),
        steps: steps.iter().map(|s| s.to_string()).collect(),
        model: model.into(),
        ..AnalyzePipelineRequest::default()
    };
    client.analyze_document_progressive(req).await.expect_err("the model is refused")
}

/// The gRPC code, the turbo code and field of the trailing metadata, and
/// the message.
fn parts(status: &Status) -> (Code, i32, u32, &str) {
    let number = |key: &str| status.metadata().get(key).unwrap().to_str().unwrap().to_owned();
    (status.code(), number("turbo-code").parse().unwrap(), number("turbo-field").parse().unwrap(), status.message())
}

/// A served model given to a profile that reads none is not called
/// unknown. The refusal names the `model` field and the profile, and
/// says that the model is served.
#[tokio::test]
async fn a_served_model_a_profile_does_not_use_is_an_invalid_argument() {
    let (server, mut client) = serve().await;
    let status = refusal(&mut client, "minimal-v1", &[], NAME).await;
    let message = "TURBO_E_INVALID_ARGUMENT field 7: profile 'minimal-v1' uses no model; leave model empty \
                   (model \"tiny-bert-bundle\" is served but has no vocabulary for this profile)";
    assert_eq!(parts(&status), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT, 7, message));
    server.stop().await;
}

/// The same for a list of steps, which has no profile to name.
#[tokio::test]
async fn a_served_model_a_step_list_does_not_use_is_an_invalid_argument() {
    let (server, mut client) = serve().await;
    let status = refusal(&mut client, "", &["turbo-sentdetect:rules"], NAME).await;
    let message = "TURBO_E_INVALID_ARGUMENT field 7: pipeline uses no model; leave model empty \
                   (model \"tiny-bert-bundle\" is served but has no vocabulary for this pipeline)";
    assert_eq!(parts(&status), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT, 7, message));
    server.stop().await;
}

/// Listed steps override the profile, so a refusal of them names the
/// pipeline whatever the `profile` field holds beside them: a profile
/// that reads no model, and one that reads one.
#[tokio::test]
async fn a_step_list_sent_with_a_profile_is_refused_as_a_pipeline() {
    let (server, mut client) = serve().await;
    let message = "TURBO_E_INVALID_ARGUMENT field 7: pipeline uses no model; leave model empty \
                   (model \"tiny-bert-bundle\" is served but has no vocabulary for this pipeline)";
    for profile in ["minimal-v1", "default-v1"] {
        let status = refusal(&mut client, profile, &["turbo-sentdetect:rules"], NAME).await;
        assert_eq!(parts(&status), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT, 7, message), "{profile}");
    }
    server.stop().await;
}

/// A name that is not served is not found, in the words every other call
/// uses, whether a profile, a step list or both were asked for.
#[tokio::test]
async fn a_model_that_is_not_served_is_not_found() {
    let (server, mut client) = serve().await;
    let message = "TURBO_E_BUNDLE_NOT_FOUND: no model no-such-model is served here";
    let listed = &["turbo-sentdetect:rules"][..];
    for (profile, steps) in [("minimal-v1", &[][..]), ("", listed), ("minimal-v1", listed)] {
        let status = refusal(&mut client, profile, steps, "no-such-model").await;
        assert_eq!(parts(&status), (Code::NotFound, TURBO_E_BUNDLE_NOT_FOUND, 0, message), "{profile:?} {steps:?}");
    }
    server.stop().await;
}
