//! gRPC Server Reflection (`v1` and `v1alpha`) over the compiled server
//! descriptors, advertising only the services actually mounted on the listener.

use tonic_reflection::server::{Builder, v1, v1alpha};

use crate::proto;

/// Returns the fully-qualified gRPC service names mounted on [`crate::Server`].
/// `TurboAuditService` is a separate receiver protocol and is omitted;
/// `TurboSinkService` is included only when a receiver is mounted.
fn advertised_services(include_sink: bool) -> Vec<&'static str> {
    let mut services = vec![
        proto::grpc_inference_service_server::SERVICE_NAME,
        proto::result::analysis_service_server::SERVICE_NAME,
        proto::search::turbo_search_service_server::SERVICE_NAME,
        proto::health::health_server::SERVICE_NAME,
        proto::vocabulary::turbo_vocabulary_service_server::SERVICE_NAME,
        proto::training::turbo_catalog_service_server::SERVICE_NAME,
        proto::training::turbo_training_service_server::SERVICE_NAME,
        tonic_reflection::pb::v1::server_reflection_server::SERVICE_NAME,
        tonic_reflection::pb::v1alpha::server_reflection_server::SERVICE_NAME,
    ];
    if include_sink {
        services.push(proto::sink::turbo_sink_service_server::SERVICE_NAME);
    }
    services.sort_unstable();
    services
}

fn configured_builder(include_sink: bool) -> Builder<'static> {
    let mut builder = Builder::configure()
        .register_encoded_file_descriptor_set(proto::FILE_DESCRIPTOR_SET)
        .register_encoded_file_descriptor_set(tonic_reflection::pb::v1::FILE_DESCRIPTOR_SET)
        .register_encoded_file_descriptor_set(tonic_reflection::pb::v1alpha::FILE_DESCRIPTOR_SET)
        .include_reflection_service(false);
    for name in advertised_services(include_sink) {
        builder = builder.with_service_name(name);
    }
    builder
}

/// Builds the `v1` and `v1alpha` reflection services bounded by the server's
/// message decoding and encoding limits.
pub(crate) fn services(
    max_message_bytes: usize,
    max_reply_bytes: usize,
    include_sink: bool,
) -> Result<
    (
        v1::ServerReflectionServer<impl v1::ServerReflection>,
        v1alpha::ServerReflectionServer<impl v1alpha::ServerReflection>,
    ),
    String,
> {
    let refl_v1 = configured_builder(include_sink)
        .build_v1()
        .map_err(|e| format!("reflection v1 setup: {e}"))?
        .max_decoding_message_size(max_message_bytes)
        .max_encoding_message_size(max_reply_bytes);
    let refl_v1alpha = configured_builder(include_sink)
        .build_v1alpha()
        .map_err(|e| format!("reflection v1alpha setup: {e}"))?
        .max_decoding_message_size(max_message_bytes)
        .max_encoding_message_size(max_reply_bytes);
    Ok((refl_v1, refl_v1alpha))
}
