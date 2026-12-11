//! The gRPC calls the routes make. Each is made as its handler is called
//! over the wire: the request's `x-turbo-priority` as the call's
//! metadata, its `grpc-timeout` as the deadline the handler reads and
//! the call is cut at, and the request and answer messages held to the
//! sizes gRPC holds them to.

use std::future::Future;

use axum::body::Body;
use axum::http::HeaderMap;
use prost::Message;
use tokio_stream::StreamExt as _;
use tonic::metadata::MetadataMap;

use super::error::Refusal;
use super::{Edge, Gone, chunks, cohere_embed, embeddings, rerank};
use crate::analysis::Analysis;
use crate::api::Failure;
use crate::deadline::{Deadline, GRPC_TIMEOUT_HEADER, deadline_status};
use crate::kserve::Inference;
use crate::priority::PRIORITY_HEADER;
use crate::proto::grpc_inference_service_server::GrpcInferenceService;
use crate::proto::result::analysis_service_server::AnalysisService;
use crate::proto::result::analyze_progressive_event::Event;
use crate::proto::result::{AnalysisStepFailure, AnalyzePipelineRequest, DocumentGraphResponse};

fn refused(status: tonic::Status) -> Refusal {
    Refusal::from_status(&status)
}

fn task_failed(e: tokio::task::JoinError) -> Refusal {
    Refusal::internal(format!("the answer's task failed: {e}"))
}

/// The refusal of a pipeline step that failed, as the step's own status.
fn step_failed(step: AnalysisStepFailure) -> Refusal {
    match step.failure {
        Some(f) => refused(crate::status::to_status(&Failure::new(f.turbo_code, f.field, f.message), &[])),
        None => Refusal::internal(format!("step {} failed", step.step_id)),
    }
}

impl Edge {
    /// Parses `grpc-timeout` once for an HTTP request and arms `gone` so a
    /// client hangup trips this deadline.
    fn start_deadline(&self, headers: &HeaderMap, gone: &mut Gone<'_>) -> Result<Deadline, Refusal> {
        let mut metadata = HeaderMap::new();
        if let Some(value) = headers.get(GRPC_TIMEOUT_HEADER) {
            metadata.insert(GRPC_TIMEOUT_HEADER, value.clone());
        }
        let deadline = Deadline::from_headers(&metadata).map_err(refused)?;
        if deadline.is_expired() {
            self.state.metrics.record_cancelled_before_exec();
            return Err(refused(deadline_status()));
        }
        gone.deadline = Some(deadline.clone());
        Ok(deadline)
    }

    /// `message` as the request of a gRPC call under an already-started
    /// `deadline`. `what` names the message in the refusal of one over the limit.
    fn build_call<T: Message>(
        &self,
        what: &str,
        headers: &HeaderMap,
        message: T,
        deadline: &Deadline,
    ) -> Result<tonic::Request<T>, Refusal> {
        if message.encoded_len() > self.max_request_bytes {
            return Err(Refusal::too_large(&format!("the request as {what} message"), self.max_request_bytes));
        }
        if deadline.is_expired() {
            self.state.metrics.record_cancelled_before_exec();
            return Err(refused(deadline_status()));
        }
        let mut metadata = HeaderMap::new();
        for name in [PRIORITY_HEADER, GRPC_TIMEOUT_HEADER, crate::otel::TRACEPARENT_HEADER] {
            if let Some(value) = headers.get(name) {
                metadata.insert(name, value.clone());
            }
        }
        let mut call = tonic::Request::from_parts(MetadataMap::from_headers(metadata), Default::default(), message);
        call.extensions_mut().insert(deadline.clone());
        Ok(call)
    }

    /// `message` as the request of a gRPC call, and the call's deadline.
    /// `what` names the message in the refusal of one over the limit.
    fn call<T: Message>(
        &self,
        what: &str,
        headers: &HeaderMap,
        message: T,
        gone: &mut Gone<'_>,
    ) -> Result<(tonic::Request<T>, Deadline), Refusal> {
        let deadline = self.start_deadline(headers, gone)?;
        let call = self.build_call(what, headers, message, &deadline)?;
        Ok((call, deadline))
    }

    /// What `answered` gives, cut at the deadline's hard instant.
    async fn within<T>(deadline: &Deadline, answered: impl Future<Output = Result<T, Refusal>>) -> Result<T, Refusal> {
        match deadline.hard_at() {
            Some(at) => tokio::select! {
                biased;
                out = answered => out,
                () = tokio::time::sleep_until(at) => {
                    deadline.trip();
                    Err(refused(deadline_status()))
                }
            },
            None => answered.await,
        }
    }

    /// `answer`, unless gRPC would refuse to send a message of its size.
    fn reply<T: Message>(&self, answer: T) -> Result<T, Refusal> {
        match answer.encoded_len() > self.max_reply_bytes {
            true => Err(Refusal::reply_too_large(self.max_reply_bytes)),
            false => Ok(answer),
        }
    }

    fn analysis(&self) -> Result<&Analysis, Refusal> {
        let starting = || refused(tonic::Status::unavailable("the server is still starting"));
        self.analysis.get().map(|a| &**a).ok_or_else(starting)
    }

    /// `POST /v1/embeddings`: one ModelInfer.
    pub(super) async fn embeddings(
        &self,
        headers: &HeaderMap,
        body: Body,
        gone: &mut Gone<'_>,
    ) -> Result<String, Refusal> {
        let body = self.read_body(headers, body).await?;
        let request = embeddings::parse(&body)?;
        drop(body);
        let encoding = request.encoding;
        let (call, deadline) = self.call("a ModelInfer", headers, request.into_infer(), gone)?;
        let inference = Inference { state: self.state.clone() };
        let answered = async { inference.model_infer(call).await.map_err(refused) };
        let answer = self.reply(Self::within(&deadline, answered).await?.into_inner())?;
        // Writing a large batch's numbers takes a while: off the async workers.
        tokio::task::spawn_blocking(move || embeddings::render(&answer, encoding)).await.map_err(task_failed)?
    }

    /// `POST /v2/embed`: one ModelInfer pass per quantization the types need.
    /// Each answer is copied out and dropped before the next pass, so a
    /// one-session model can serve every type.
    pub(super) async fn cohere_embed(
        &self,
        headers: &HeaderMap,
        body: Body,
        gone: &mut Gone<'_>,
    ) -> Result<String, Refusal> {
        let body = self.read_body(headers, body).await?;
        let request = cohere_embed::parse(&body)?;
        drop(body);
        let caps = self.capabilities()?;
        let bundle = caps.bundles.iter().find(|b| b.name == request.model);
        let warning = bundle.and_then(|b| cohere_embed::input_type_warning(request.input_type, &b.roles));
        let int8_width = bundle.and_then(|b| cohere_embed::int8_width(request.output_dimension, &b.widths));
        let deadline = self.start_deadline(headers, gone)?;
        let mut answers = Vec::new();
        for mode in request.quant_modes() {
            let call = self.build_call("a ModelInfer", headers, request.to_infer(mode, int8_width), &deadline)?;
            let inference = Inference { state: self.state.clone() };
            let answered = async { inference.model_infer(call).await.map_err(refused) };
            let answer = self.reply(Self::within(&deadline, answered).await?.into_inner())?;
            answers.push(cohere_embed::extract_pass(mode, &answer)?);
            drop(answer);
        }
        tokio::task::spawn_blocking(move || cohere_embed::render(&request, &answers, warning.as_deref()))
            .await
            .map_err(task_failed)?
    }

    /// `POST /v1/rerank`: one RerankAndHighlight.
    pub(super) async fn rerank(&self, headers: &HeaderMap, body: Body, gone: &mut Gone<'_>) -> Result<String, Refusal> {
        let body = self.read_body(headers, body).await?;
        let request = rerank::parse(&body)?;
        drop(body);
        let shape = rerank::Shape {
            model: request.model.clone(),
            documents: request.return_documents.then(|| request.documents.clone()),
            spans: request.spans.is_some(),
        };
        let (call, deadline) = self.call("a RerankAndHighlight", headers, request.into_grpc(), gone)?;
        let analysis = self.analysis()?;
        let answered = async { analysis.rerank_and_highlight(call).await.map_err(refused) };
        let answer = self.reply(Self::within(&deadline, answered).await?.into_inner())?;
        rerank::render(&answer, &shape)
    }

    /// `POST /v1/chunks`: one AnalyzeDocumentProgressive, read to its end.
    pub(super) async fn chunks(&self, headers: &HeaderMap, body: Body, gone: &mut Gone<'_>) -> Result<String, Refusal> {
        let body = self.read_body(headers, body).await?;
        let request = chunks::parse(&body)?;
        drop(body);
        let shape = chunks::Shape {
            model: request.model.clone(),
            offsets: request.offsets,
            embeddings: request.embeddings,
            text: request.chunk_text,
        };
        let (call, deadline) = self.call("an AnalyzeDocumentProgressive", headers, request.into_grpc(), gone)?;
        let analysis = self.analysis()?;
        let complete = Self::within(&deadline, self.progressive(analysis, call)).await?;
        tokio::task::spawn_blocking(move || chunks::render(&complete, &shape)).await.map_err(task_failed)?
    }

    /// The Complete event of one AnalyzeDocumentProgressive, or the
    /// refusal its caller reads from the stream: the call's own status,
    /// or the failure of the first step that failed.
    async fn progressive(
        &self,
        analysis: &Analysis,
        call: tonic::Request<AnalyzePipelineRequest>,
    ) -> Result<DocumentGraphResponse, Refusal> {
        let mut events = analysis.analyze_document_progressive(call).await.map_err(refused)?.into_inner();
        let (mut complete, mut failed) = (None, None);
        while let Some(event) = events.next().await {
            match self.reply(event.map_err(refused)?)?.event {
                Some(Event::Complete(done)) => complete = Some(done),
                Some(Event::StepFailed(step)) if failed.is_none() => failed = Some(step),
                _ => {}
            }
        }
        if let Some(step) = failed {
            return Err(step_failed(step));
        }
        complete.ok_or_else(|| Refusal::internal("the AnalyzeDocumentProgressive stream ended with no Complete event"))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::http::{Request, header};

    use super::*;
    use crate::state::State;

    /// The listener is bound before the server makes the analysis
    /// service's handler. A request for one of its routes in between is
    /// answered UNAVAILABLE, a 503 a client retries, and counted as the
    /// call it would have made.
    #[tokio::test]
    async fn an_analysis_route_before_its_handler_is_there_is_unavailable() {
        let state = Arc::new(State::new(Vec::new(), Vec::new()));
        let edge = Edge::new(state.clone(), None, 1 << 20, 1 << 20);
        for (path, body) in [
            (crate::edge::RERANK, r#"{"model":"m","query":"q","documents":["a"]}"#),
            (crate::edge::CHUNKS, r#"{"model":"m","text":"t"}"#),
        ] {
            let request = Request::post(path).header(header::CONTENT_TYPE, "application/json").body(Body::from(body));
            let reply = edge.answer(request.unwrap()).await;
            assert_eq!(reply.status().as_u16(), 503, "{path}");
            let body = axum::body::to_bytes(reply.into_body(), 4096).await.unwrap();
            let body = String::from_utf8_lossy(&body).into_owned();
            assert!(body.contains("the server is still starting") && body.contains("\"UNAVAILABLE\""), "{body}");
        }
        let counted = state.metrics.render(&state, crate::metrics::Format::Text);
        for call in ["RerankAndHighlight", "AnalyzeDocumentProgressive"] {
            let line =
                format!("rpc_method=\"turbo.result.v1.AnalysisService/{call}\",rpc_status_code=\"UNAVAILABLE\"}} 1");
            assert!(counted.contains(&line), "{call}: {counted}");
        }
    }

    /// A second quantization pass keeps the deadline the first pass
    /// started. Parsing `grpc-timeout` again would give each pass a full
    /// new clock.
    #[tokio::test]
    async fn a_later_pass_keeps_the_first_pass_deadline() {
        let state = Arc::new(State::new(Vec::new(), Vec::new()));
        let edge = Edge::new(state, None, 1 << 20, 1 << 20);
        let mut headers = HeaderMap::new();
        headers.insert(GRPC_TIMEOUT_HEADER, "5S".parse().unwrap());
        let mut gone = Gone {
            edge: &edge,
            call: "/inference.GRPCInferenceService/ModelInfer",
            start: std::time::Instant::now(),
            deadline: None,
            answered: true,
        };
        let msg = AnalyzePipelineRequest::default();
        let started = edge.start_deadline(&headers, &mut gone).unwrap();
        let stop = started.stop_at().unwrap();
        let first = edge.build_call("a ModelInfer", &headers, msg.clone(), &started).unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        let again = edge.build_call("a ModelInfer", &headers, msg, &started).unwrap();
        assert_eq!(first.extensions().get::<Deadline>().and_then(Deadline::stop_at), Some(stop));
        assert_eq!(again.extensions().get::<Deadline>().and_then(Deadline::stop_at), Some(stop));
        assert_eq!(gone.deadline.as_ref().and_then(Deadline::stop_at), Some(stop));
        let fresh = Deadline::from_headers(&headers).unwrap().stop_at().unwrap();
        assert!(fresh > stop + std::time::Duration::from_millis(20));
    }

    /// The trace context of the HTTP request rides on every gRPC call built
    /// from it, next to the priority and the deadline.
    #[tokio::test]
    async fn a_built_call_carries_the_trace_context() {
        let state = Arc::new(State::new(Vec::new(), Vec::new()));
        let edge = Edge::new(state, None, 1 << 20, 1 << 20);
        let mut headers = HeaderMap::new();
        headers.insert(GRPC_TIMEOUT_HEADER, "5S".parse().unwrap());
        let parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
        headers.insert(crate::otel::TRACEPARENT_HEADER, parent.parse().unwrap());
        let mut gone = Gone {
            edge: &edge,
            call: "/inference.GRPCInferenceService/ModelInfer",
            start: std::time::Instant::now(),
            deadline: None,
            answered: true,
        };
        let started = edge.start_deadline(&headers, &mut gone).unwrap();
        let call = edge.build_call("a ModelInfer", &headers, AnalyzePipelineRequest::default(), &started).unwrap();
        let sent = call.metadata().get(crate::otel::TRACEPARENT_HEADER).and_then(|v| v.to_str().ok());
        assert_eq!(sent, Some(parent));
    }
}
