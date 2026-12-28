//! gRPC Server Reflection (`v1` and `v1alpha`) over the compiled server
//! descriptors, advertising only the services actually mounted on the listener.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::Arc;

use prost_reflect::DescriptorPool;
use tokio_stream::{Stream, StreamExt};
use tonic::{Request, Response, Status, Streaming};
use tonic_reflection::pb::{v1, v1alpha};

use crate::proto;

/// Returns the fully-qualified gRPC service names mounted on [`crate::Server`].
/// `TurboAuditService` is a separate receiver protocol and is omitted;
/// `TurboSinkService` is included only when a receiver is mounted. The
/// light build mounts neither it nor the search, vocabulary and training
/// services (docs/kserve-lite.md).
pub(crate) fn advertised_services(include_sink: bool) -> Vec<&'static str> {
    let mut services = vec![
        proto::grpc_inference_service_server::SERVICE_NAME,
        proto::result::analysis_service_server::SERVICE_NAME,
        #[cfg(feature = "full")]
        proto::search::turbo_search_service_server::SERVICE_NAME,
        proto::health::health_server::SERVICE_NAME,
        #[cfg(feature = "full")]
        proto::vocabulary::turbo_vocabulary_service_server::SERVICE_NAME,
        #[cfg(feature = "full")]
        proto::ontology::turbo_ontology_trainer_service_server::SERVICE_NAME,
        proto::training::turbo_catalog_service_server::SERVICE_NAME,
        #[cfg(feature = "full")]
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

// Root file first. Files shared between replies are encoded and stored only once.
type FileClosure = Arc<[Arc<[u8]>]>;

struct Descriptors {
    services: Vec<&'static str>,
    files: HashMap<String, FileClosure>,
    symbols: HashMap<String, FileClosure>,
}

impl Descriptors {
    fn new(include_sink: bool) -> Result<Self, prost_reflect::DescriptorError> {
        let mut pool = DescriptorPool::decode(proto::FILE_DESCRIPTOR_SET)?;
        pool.decode_file_descriptor_set(v1::FILE_DESCRIPTOR_SET)?;
        pool.decode_file_descriptor_set(v1alpha::FILE_DESCRIPTOR_SET)?;
        let encoded: Vec<Arc<[u8]>> = pool.files().map(|file| file.encode_to_vec().into()).collect();
        let mut files = HashMap::<String, FileClosure>::new();
        for root in pool.files() {
            let mut pending = vec![root.clone()];
            let mut seen = HashSet::new();
            let mut closure = Vec::new();
            while let Some(file) = pending.pop() {
                if seen.insert(file.index()) {
                    closure.push(Arc::clone(&encoded[file.index()]));
                    pending.extend(file.dependencies());
                }
            }
            files.insert(root.name().to_owned(), closure.into());
        }
        let mut symbols = HashMap::new();
        let mut index = |name: &str, file: &prost_reflect::FileDescriptor| {
            symbols.insert(name.to_owned(), Arc::clone(&files[file.name()]));
        };
        for message in pool.all_messages() {
            let file = message.parent_file();
            index(message.full_name(), &file);
            for field in message.fields() {
                index(field.full_name(), &file);
            }
            for oneof in message.oneofs() {
                index(oneof.full_name(), &file);
            }
        }
        for enumeration in pool.all_enums() {
            let file = enumeration.parent_file();
            index(enumeration.full_name(), &file);
            for value in enumeration.values() {
                index(value.full_name(), &file);
            }
        }
        for service in pool.services() {
            let file = service.parent_file();
            index(service.full_name(), &file);
            for method in service.methods() {
                index(method.full_name(), &file);
            }
        }
        Ok(Self { services: advertised_services(include_sink), files, symbols })
    }
}

#[derive(Clone)]
pub(crate) struct Reflection(Arc<Descriptors>);

// Both protocols have the same operations and distinct generated protobuf types.
macro_rules! serve_reflection {
    ($protocol:ident) => {
        #[tonic::async_trait]
        impl $protocol::server_reflection_server::ServerReflection for Reflection {
            type ServerReflectionInfoStream =
                Pin<Box<dyn Stream<Item = Result<$protocol::ServerReflectionResponse, Status>> + Send>>;

            async fn server_reflection_info(
                &self,
                request: Request<Streaming<$protocol::ServerReflectionRequest>>,
            ) -> Result<Response<Self::ServerReflectionInfoStream>, Status> {
                use $protocol::server_reflection_request::MessageRequest;
                use $protocol::server_reflection_response::MessageResponse;

                let descriptors = Arc::clone(&self.0);
                let replies = request.into_inner().map(move |request| {
                    // A decoding or body-limit error must reach the response trailers.
                    let request = request?;
                    let file_response = |files: &FileClosure| {
                        MessageResponse::FileDescriptorResponse($protocol::FileDescriptorResponse {
                            file_descriptor_proto: files.iter().map(|file| file.to_vec()).collect(),
                        })
                    };
                    let reply = match request.message_request.as_ref() {
                        Some(MessageRequest::FileByFilename(name)) => descriptors
                            .files
                            .get(name)
                            .map(file_response)
                            .ok_or_else(|| Status::not_found(format!("file '{name}' not found")))?,
                        Some(MessageRequest::FileContainingSymbol(name)) => descriptors
                            .symbols
                            .get(name)
                            .map(file_response)
                            .ok_or_else(|| Status::not_found(format!("symbol '{name}' not found")))?,
                        Some(MessageRequest::ListServices(_)) => {
                            MessageResponse::ListServicesResponse($protocol::ListServiceResponse {
                                service: descriptors
                                    .services
                                    .iter()
                                    .map(|&name| $protocol::ServiceResponse { name: name.to_owned() })
                                    .collect(),
                            })
                        }
                        Some(MessageRequest::AllExtensionNumbersOfType(_)) => {
                            MessageResponse::AllExtensionNumbersResponse($protocol::ExtensionNumberResponse::default())
                        }
                        Some(MessageRequest::FileContainingExtension(_)) => {
                            return Err(Status::not_found("extensions are not supported"));
                        }
                        None => return Err(Status::invalid_argument("invalid MessageRequest")),
                    };
                    Ok($protocol::ServerReflectionResponse {
                        valid_host: request.host.clone(),
                        original_request: Some(request),
                        message_response: Some(reply),
                    })
                });
                Ok(Response::new(Box::pin(replies)))
            }
        }
    };
}

serve_reflection!(v1);
serve_reflection!(v1alpha);

type V1 = v1::server_reflection_server::ServerReflectionServer<Reflection>;
type V1Alpha = v1alpha::server_reflection_server::ServerReflectionServer<Reflection>;

/// Builds both reflection services over one descriptor index.
pub(crate) fn services(
    max_message_bytes: usize,
    max_reply_bytes: usize,
    include_sink: bool,
) -> Result<(V1, V1Alpha), String> {
    let service = Reflection(Arc::new(Descriptors::new(include_sink).map_err(|e| format!("reflection setup: {e}"))?));
    Ok((
        V1::new(service.clone())
            .max_decoding_message_size(max_message_bytes)
            .max_encoding_message_size(max_reply_bytes),
        V1Alpha::new(service).max_decoding_message_size(max_message_bytes).max_encoding_message_size(max_reply_bytes),
    ))
}
