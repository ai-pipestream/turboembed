//! The AnalysisService rpcs (proto/turbo_analysis.proto,
//! docs/grpc-analysis.md): the capability listing, LoadBundle and
//! UnloadBundle, and the four result round trips. Load and unload are
//! admin calls: the server serves them only when started with the
//! admin flag (default off), and a request's registration is its own
//! Arc identity from registration through loading and rollback.

use std::sync::Arc;

use tonic::{Request, Response, Status};

use crate::api::{Failure, TURBO_E_INTERNAL, TURBO_E_INVALID_STATE, TURBO_E_UNSUPPORTED};
use crate::capabilities::{
    bundle_capabilities, gliner_capabilities, load_config, relation_capabilities, result_limits, server_limits,
};
use crate::kserve::Reply;
use crate::progressive;
use crate::proto::result::analysis_service_server::AnalysisService;
use crate::proto::result::{
    AnalyzePipelineRequest, AnalyzeQueryRequest, AnalyzeQueryResponse, AnalyzeStreamRequest, CapabilitiesRequest,
    CapabilitiesResponse, ChunkLevelsResult, DocumentGraphRequest, DocumentGraphResponse, DocumentWindowRequest,
    DocumentWindowResponse, ExtractionResult, FormatDocumentRequest, FormatDocumentResponse,
    InspectDocumentGraphRequest, ListOutputFormatsRequest, ListOutputFormatsResponse, LoadBundleRequest,
    LoadBundleResponse, MultiResVectorsResult, ProjectChunksRequest, ProjectChunksResponse,
    ProjectSearchDocumentRequest, RecordsResult, RerankAndHighlightRequest, RerankAndHighlightResponse,
    RerankScoresResult, SearchDocumentProjection, SparseTermsResult, TokenVectorsResult, TypedDocumentResult,
    UnloadBundleRequest, UnloadBundleResponse,
};
use crate::results::Wire;
use crate::results::{
    extraction::Extraction, layers::ChunkLevels, multires::MultiResVectorsWire, records::RecordSet,
    rerank::RerankScores, tokens::TokenVectors,
};
use crate::state::State;
use crate::status::to_status;
use crate::stream;
use turbo_analysis::View;
use turbo_analysis_layers::SparseTerms;

pub(crate) struct Analysis {
    pub(crate) state: Arc<State>,
    /// Whether the admin calls, LoadBundle and UnloadBundle, are served
    /// (the server's --admin flag, off by default).
    pub(crate) admin: bool,
    /// Where completed stream documents are forwarded, when anywhere.
    pub(crate) sink: Option<Arc<crate::sink::SinkForwarder>>,
    /// The model catalog, whose acceptance file LoadBundle checks a
    /// bundle's licence against (catalog/gate.rs); none without one.
    pub(crate) catalog: Option<crate::catalog::Catalog>,
    /// What a request's PiiOutputOptions may turn on (#1904).
    pub(crate) pii_policy: crate::results::disclosure::PiiOutputPolicy,
    /// PII value release to granted services (#1909); none withholds
    /// every value.
    pub(crate) release: Option<Arc<crate::release::Release>>,
}

fn plain(f: Failure) -> Status {
    to_status(&f, &[])
}

/// The refusal every LoadBundle and UnloadBundle gets when the server
/// was not started with the admin flag.
fn not_admin(what: &str) -> Status {
    plain(Failure::new(
        TURBO_E_UNSUPPORTED,
        0,
        format!("{what} is admin-only: start the server with --admin to serve it"),
    ))
}

/// Validates a result message the way the layer it mirrors checks
/// itself, and answers with the message unchanged.
fn round_trip<M, W>(req: Request<M>) -> Reply<M>
where
    W: Wire<Msg = M>,
{
    W::from_msg(req.get_ref()).map_err(plain)?;
    Ok(Response::new(req.into_inner()))
}

#[tonic::async_trait]
impl AnalysisService for Analysis {
    type AnalyzeStreamStream = stream::handler::AnswerStream;
    type AnalyzeDocumentProgressiveStream = progressive::ProgressiveStream;

    async fn capabilities(&self, _: Request<CapabilitiesRequest>) -> Reply<CapabilitiesResponse> {
        let mut bundles = Vec::new();
        for m in self.state.listing() {
            if let Some(loaded) = m.loaded.get() {
                bundles.push(bundle_capabilities(&m.name, loaded).map_err(plain)?);
            } else if let Some(model) = m.gliner.get() {
                bundles.push(gliner_capabilities(
                    &m.name,
                    model,
                    &m.vocabulary,
                    m.placement.get().map(|p| p.execution.clone()),
                ));
            } else if let Some(model) = m.relations.get() {
                bundles.push(relation_capabilities(
                    &m.name,
                    model,
                    &m.vocabulary,
                    m.placement.get().map(|p| p.execution.clone()),
                ));
            }
        }
        // No runtime yet, before the first load: nothing was logged.
        let (runtime_warnings, runtime_warnings_dropped) =
            self.state.runtime.get().map(|rt| rt.log().warnings()).unwrap_or_default();
        Ok(Response::new(CapabilitiesResponse {
            bundles,
            limits: Some(result_limits()),
            server: Some(server_limits()),
            profiles: progressive::profile_capabilities(),
            runtime_warnings,
            runtime_warnings_dropped,
        }))
    }

    async fn load_bundle(&self, req: Request<LoadBundleRequest>) -> Reply<LoadBundleResponse> {
        if !self.admin {
            return Err(not_admin("LoadBundle"));
        }
        let req = req.into_inner();
        let (name, config) = load_config(&req).map_err(plain)?;
        if let Some(catalog) = self.catalog.clone() {
            let (bundle, user) = (req.bundle.clone(), req.user.clone());
            tokio::task::spawn_blocking(move || crate::catalog::check_load(&catalog, &bundle, &user, 12))
                .await
                .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the licence check failed: {e}"))))?
                .map_err(plain)?;
        }
        let vocabulary = match req.vocabulary.clone() {
            Some(v) => {
                let resolver = self.state.vocabulary_resolver.clone();
                tokio::task::spawn_blocking(move || resolver.resolve_binding(&v))
                    .await
                    .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the vocabulary check failed: {e}"))))?
                    .map_err(plain)?
            }
            None => Default::default(),
        };
        // The registration this request owns, by identity, through
        // loading, the answer, and rollback: a same-named replacement is
        // a different Arc and is never touched.
        let registered = self.state.add_with_vocabulary(name, config, vocabulary).map_err(plain)?;
        let state = self.state.clone();
        let loading = registered.clone();
        let loaded = tokio::task::spawn_blocking(move || state.load_one(&loading)).await;
        let loaded =
            loaded.map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the load's task failed: {e}"))))?;
        if let Err(e) = loaded {
            let _ = self.state.remove_if(&registered);
            return Err(e.to_status());
        }
        let capabilities = if let Some(loaded) = registered.loaded.get() {
            bundle_capabilities(&registered.name, loaded).map_err(plain)?
        } else if let Some(model) = registered.gliner.get() {
            gliner_capabilities(
                &registered.name,
                model,
                &registered.vocabulary,
                registered.placement.get().map(|p| p.execution.clone()),
            )
        } else if let Some(model) = registered.relations.get() {
            relation_capabilities(
                &registered.name,
                model,
                &registered.vocabulary,
                registered.placement.get().map(|p| p.execution.clone()),
            )
        } else {
            return Err(plain(Failure::new(
                TURBO_E_INVALID_STATE,
                0,
                format!("model {} is not loaded yet", registered.name),
            )));
        };
        Ok(Response::new(LoadBundleResponse { capabilities: Some(capabilities) }))
    }

    async fn unload_bundle(&self, req: Request<UnloadBundleRequest>) -> Reply<UnloadBundleResponse> {
        if !self.admin {
            return Err(not_admin("UnloadBundle"));
        }
        let req = req.into_inner();
        self.state.remove(&req.name).map_err(plain)?;
        Ok(Response::new(UnloadBundleResponse {}))
    }

    async fn round_trip_sparse_terms(&self, req: Request<SparseTermsResult>) -> Reply<SparseTermsResult> {
        round_trip::<_, SparseTerms<View>>(req)
    }

    async fn round_trip_token_vectors(&self, req: Request<TokenVectorsResult>) -> Reply<TokenVectorsResult> {
        round_trip::<_, TokenVectors>(req)
    }

    async fn round_trip_multi_res_vectors(&self, req: Request<MultiResVectorsResult>) -> Reply<MultiResVectorsResult> {
        round_trip::<_, MultiResVectorsWire>(req)
    }

    async fn round_trip_rerank_scores(&self, req: Request<RerankScoresResult>) -> Reply<RerankScoresResult> {
        round_trip::<_, RerankScores>(req)
    }

    async fn round_trip_extraction(&self, req: Request<ExtractionResult>) -> Reply<ExtractionResult> {
        round_trip::<_, Extraction>(req)
    }

    async fn round_trip_records(&self, req: Request<RecordsResult>) -> Reply<RecordsResult> {
        round_trip::<_, RecordSet>(req)
    }

    async fn round_trip_chunk_levels(&self, req: Request<ChunkLevelsResult>) -> Reply<ChunkLevelsResult> {
        let msg = req.into_inner();
        let cl = ChunkLevels::from_msg(&msg).map_err(plain)?;
        let out = match ChunkLevels::citations_from_msg(&msg).map_err(plain)? {
            Some(c) => cl.to_msg_with_citations(&c),
            None => cl.to_msg(),
        };
        Ok(Response::new(out))
    }

    async fn round_trip_document_graph(&self, req: Request<DocumentGraphRequest>) -> Reply<DocumentGraphResponse> {
        // Import and re-export can walk a whole document; keep the
        // async runtime free of it.
        let req = req.into_inner();
        let policy = self.pii_policy;
        let out =
            tokio::task::spawn_blocking(move || crate::results::document::round_trip_document_under(&req, policy))
                .await
                .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the round trip's task failed: {e}"))))?;
        Ok(Response::new(out.map_err(plain)?))
    }

    async fn inspect_document_graph(&self, req: Request<InspectDocumentGraphRequest>) -> Reply<TypedDocumentResult> {
        // The calling service is the connection's verified certificate,
        // read before the request's own fields are (#1909).
        let service = crate::release::identity::of(&req);
        let req = req.into_inner();
        let policy = self.pii_policy;
        if let (Some(release), Some(form)) = (&self.release, crate::release::asked(&req)) {
            return Ok(Response::new(release.clone().inspect(service, req, form, policy).await.map_err(plain)?));
        }
        let out =
            tokio::task::spawn_blocking(move || crate::results::typed::inspect_document_graph_under(&req, policy))
                .await
                .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the inspect task failed: {e}"))))?;
        Ok(Response::new(out.map_err(plain)?))
    }

    async fn round_trip_typed_document(&self, req: Request<TypedDocumentResult>) -> Reply<TypedDocumentResult> {
        round_trip::<_, TypedDocumentResult>(req)
    }

    async fn project_search_document(
        &self,
        req: Request<ProjectSearchDocumentRequest>,
    ) -> Reply<SearchDocumentProjection> {
        let req = req.into_inner();
        let policy = self.pii_policy;
        let out = tokio::task::spawn_blocking(move || {
            crate::results::search_projection::project_search_document_under(&req, policy)
        })
        .await
        .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("project_search_document task failed: {e}"))))?;
        Ok(Response::new(out.map_err(plain)?))
    }

    async fn round_trip_search_projection(
        &self,
        req: Request<SearchDocumentProjection>,
    ) -> Reply<SearchDocumentProjection> {
        round_trip::<_, SearchDocumentProjection>(req)
    }

    async fn analyze_query(&self, req: Request<AnalyzeQueryRequest>) -> Reply<AnalyzeQueryResponse> {
        let priority =
            crate::priority::Priority::from_metadata(req.metadata())?.unwrap_or(crate::priority::Priority::Interactive);
        let deadline = crate::deadline::Deadline::from_request(&req)?;
        if deadline.is_expired() {
            self.state.metrics.record_cancelled_before_exec();
            return Err(crate::deadline::deadline_status());
        }
        let req = req.into_inner();
        let out =
            crate::results::analyze_query::analyze_query(self.state.clone(), req, priority, deadline.clone()).await;
        if deadline.is_expired() {
            return Err(crate::deadline::deadline_status());
        }
        Ok(Response::new(out.map_err(plain)?))
    }

    async fn round_trip_analyze_query(&self, req: Request<AnalyzeQueryResponse>) -> Reply<AnalyzeQueryResponse> {
        round_trip::<_, AnalyzeQueryResponse>(req)
    }

    async fn rerank_and_highlight(&self, req: Request<RerankAndHighlightRequest>) -> Reply<RerankAndHighlightResponse> {
        let priority =
            crate::priority::Priority::from_metadata(req.metadata())?.unwrap_or(crate::priority::Priority::Interactive);
        let deadline = crate::deadline::Deadline::from_request(&req)?;
        if deadline.is_expired() {
            self.state.metrics.record_cancelled_before_exec();
            return Err(crate::deadline::deadline_status());
        }
        let req = req.into_inner();
        let out =
            crate::results::rerank_highlight::rerank_and_highlight(self.state.clone(), req, priority, deadline.clone())
                .await;
        if deadline.is_expired() {
            return Err(crate::deadline::deadline_status());
        }
        Ok(Response::new(out.map_err(plain)?))
    }

    async fn round_trip_rerank_and_highlight(
        &self,
        req: Request<RerankAndHighlightResponse>,
    ) -> Reply<RerankAndHighlightResponse> {
        round_trip::<_, RerankAndHighlightResponse>(req)
    }

    async fn analyze_stream(
        &self,
        req: Request<tonic::Streaming<AnalyzeStreamRequest>>,
    ) -> Reply<Self::AnalyzeStreamStream> {
        let deadline = crate::deadline::Deadline::from_request(&req)?;
        let input = crate::stream::input::InputFailed::of(req.extensions());
        crate::stream::handler::start(self.state.clone(), req.into_inner(), self.sink.clone(), deadline, input).await
    }

    async fn analyze_document_progressive(
        &self,
        req: Request<AnalyzePipelineRequest>,
    ) -> Reply<Self::AnalyzeDocumentProgressiveStream> {
        let sink = self.sink.clone().filter(|s| s.documents());
        progressive::start_progressive(&self.state, req, sink, self.pii_policy).await
    }

    async fn inspect_document_window(&self, req: Request<DocumentWindowRequest>) -> Reply<DocumentWindowResponse> {
        let req = req.into_inner();
        let policy = self.pii_policy;
        let out = tokio::task::spawn_blocking(move || crate::inspect::inspect_document_window_under(&req, policy))
            .await
            .map_err(|e| {
                plain(Failure::new(TURBO_E_INTERNAL, 0, format!("inspect_document_window task failed: {e}")))
            })?;
        Ok(Response::new(out.map_err(plain)?))
    }

    async fn project_chunks(&self, req: Request<ProjectChunksRequest>) -> Reply<ProjectChunksResponse> {
        let priority =
            crate::priority::Priority::from_metadata(req.metadata())?.unwrap_or(crate::priority::Priority::Interactive);
        let deadline = crate::deadline::Deadline::from_request(&req)?;
        if deadline.is_expired() {
            self.state.metrics.record_cancelled_before_exec();
            return Err(crate::deadline::deadline_status());
        }
        let req = req.into_inner();
        let out = crate::inspect::query::project_chunks_served(
            self.state.clone(),
            req,
            self.pii_policy,
            priority,
            deadline.clone(),
        )
        .await;
        if deadline.is_expired() {
            return Err(crate::deadline::deadline_status());
        }
        Ok(Response::new(out.map_err(plain)?))
    }

    async fn list_output_formats(&self, req: Request<ListOutputFormatsRequest>) -> Reply<ListOutputFormatsResponse> {
        Ok(Response::new(crate::format::list_output_formats(req.get_ref())))
    }

    async fn format_document(&self, req: Request<FormatDocumentRequest>) -> Reply<FormatDocumentResponse> {
        let req = req.into_inner();
        let policy = self.pii_policy;
        let out = tokio::task::spawn_blocking(move || crate::format::format_document_under(&req, policy))
            .await
            .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("format_document task failed: {e}"))))?;
        Ok(Response::new(out.map_err(plain)?))
    }
}
