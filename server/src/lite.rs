//! The light build's AnalysisService (docs/kserve-lite.md): the
//! capability listing, ProjectChunks and the admin calls LoadBundle,
//! UnloadBundle and ReloadConfig answer as the full build's do (admin.rs),
//! and every other call of the service is UNIMPLEMENTED naming the build.
//! The search, vocabulary, training and sink services are not mounted at
//! all, so gRPC answers UNIMPLEMENTED for them itself.

use std::sync::Arc;

use tonic::{Request, Status};

use crate::kserve::Reply;
use crate::proto::result::analysis_service_server::AnalysisService;
use crate::proto::result::{
    AnalyzePipelineRequest, AnalyzeProgressiveEvent, AnalyzeQueryRequest, AnalyzeQueryResponse, AnalyzeStreamRequest,
    AnalyzeStreamResponse, CapabilitiesRequest, CapabilitiesResponse, ChunkLevelsResult, DocumentGraphRequest,
    DocumentGraphResponse, DocumentWindowRequest, DocumentWindowResponse, ExtractionResult, FormatDocumentRequest,
    FormatDocumentResponse, InspectDocumentGraphRequest, ListOutputFormatsRequest, ListOutputFormatsResponse,
    LoadBundleRequest, LoadBundleResponse, LoadConceptSchemeRequest, LoadConceptSchemeResponse, MultiResVectorsResult,
    ProjectChunksRequest, ProjectChunksResponse, ProjectSearchDocumentRequest, RecordsResult, ReloadConfigRequest,
    ReloadConfigResponse, RerankAndHighlightRequest, RerankAndHighlightResponse, RerankScoresResult,
    SearchDocumentProjection, SparseTermsResult, TokenVectorsResult, TypedDocumentResult, UnloadBundleRequest,
    UnloadBundleResponse, UnloadConceptSchemeRequest, UnloadConceptSchemeResponse,
};
use crate::results::disclosure::PiiOutputPolicy;
use crate::state::State;

pub(crate) struct Analysis {
    pub(crate) state: Arc<State>,
    /// Whether the admin calls are served (the server's --admin flag).
    pub(crate) admin: bool,
    /// The model catalog, whose acceptance file LoadBundle checks a
    /// bundle's licence against; none without one.
    pub(crate) catalog: Option<crate::catalog::Catalog>,
    /// What a ProjectChunks request's PiiOutputOptions may turn on.
    pub(crate) pii_policy: PiiOutputPolicy,
}

/// The answer of a call only the full build serves.
fn full_only<T>(rpc: &str) -> Reply<T> {
    Err(Status::unimplemented(format!("{rpc} is not served by the kserve-lite build; it needs the full turbo-kserve")))
}

/// No message: the stream of a streaming call the light build refuses.
type Never<T> = tokio_stream::Empty<Result<T, Status>>;

#[tonic::async_trait]
impl AnalysisService for Analysis {
    type AnalyzeStreamStream = Never<AnalyzeStreamResponse>;
    type AnalyzeDocumentProgressiveStream = Never<AnalyzeProgressiveEvent>;

    async fn capabilities(&self, _: Request<CapabilitiesRequest>) -> Reply<CapabilitiesResponse> {
        let listing = crate::capabilities::rpc_listing(&self.state).await;
        Ok(tonic::Response::new(listing.map_err(|f| crate::status::to_status(&f, &[]))?))
    }

    async fn project_chunks(&self, req: Request<ProjectChunksRequest>) -> Reply<ProjectChunksResponse> {
        crate::inspect::query::project_chunks(&self.state, self.pii_policy, req).await
    }

    async fn load_bundle(&self, req: Request<LoadBundleRequest>) -> Reply<LoadBundleResponse> {
        crate::admin::load_bundle(&self.state, self.admin, self.catalog.as_ref(), req.into_inner()).await
    }

    async fn unload_bundle(&self, req: Request<UnloadBundleRequest>) -> Reply<UnloadBundleResponse> {
        crate::admin::unload_bundle(&self.state, self.admin, req.into_inner())
    }

    async fn load_concept_scheme(&self, _: Request<LoadConceptSchemeRequest>) -> Reply<LoadConceptSchemeResponse> {
        full_only("LoadConceptScheme")
    }

    async fn unload_concept_scheme(
        &self,
        _: Request<UnloadConceptSchemeRequest>,
    ) -> Reply<UnloadConceptSchemeResponse> {
        full_only("UnloadConceptScheme")
    }

    async fn reload_config(&self, _: Request<ReloadConfigRequest>) -> Reply<ReloadConfigResponse> {
        crate::admin::reload_config(&self.state, self.admin).await
    }

    async fn round_trip_sparse_terms(&self, _: Request<SparseTermsResult>) -> Reply<SparseTermsResult> {
        full_only("RoundTripSparseTerms")
    }

    async fn round_trip_token_vectors(&self, _: Request<TokenVectorsResult>) -> Reply<TokenVectorsResult> {
        full_only("RoundTripTokenVectors")
    }

    async fn round_trip_multi_res_vectors(&self, _: Request<MultiResVectorsResult>) -> Reply<MultiResVectorsResult> {
        full_only("RoundTripMultiResVectors")
    }

    async fn round_trip_rerank_scores(&self, _: Request<RerankScoresResult>) -> Reply<RerankScoresResult> {
        full_only("RoundTripRerankScores")
    }

    async fn round_trip_extraction(&self, _: Request<ExtractionResult>) -> Reply<ExtractionResult> {
        full_only("RoundTripExtraction")
    }

    async fn round_trip_records(&self, _: Request<RecordsResult>) -> Reply<RecordsResult> {
        full_only("RoundTripRecords")
    }

    async fn round_trip_chunk_levels(&self, _: Request<ChunkLevelsResult>) -> Reply<ChunkLevelsResult> {
        full_only("RoundTripChunkLevels")
    }

    async fn round_trip_document_graph(&self, _: Request<DocumentGraphRequest>) -> Reply<DocumentGraphResponse> {
        full_only("RoundTripDocumentGraph")
    }

    async fn inspect_document_graph(&self, _: Request<InspectDocumentGraphRequest>) -> Reply<TypedDocumentResult> {
        full_only("InspectDocumentGraph")
    }

    async fn round_trip_typed_document(&self, _: Request<TypedDocumentResult>) -> Reply<TypedDocumentResult> {
        full_only("RoundTripTypedDocument")
    }

    async fn project_search_document(
        &self,
        _: Request<ProjectSearchDocumentRequest>,
    ) -> Reply<SearchDocumentProjection> {
        full_only("ProjectSearchDocument")
    }

    async fn round_trip_search_projection(
        &self,
        _: Request<SearchDocumentProjection>,
    ) -> Reply<SearchDocumentProjection> {
        full_only("RoundTripSearchProjection")
    }

    async fn analyze_query(&self, _: Request<AnalyzeQueryRequest>) -> Reply<AnalyzeQueryResponse> {
        full_only("AnalyzeQuery")
    }

    async fn round_trip_analyze_query(&self, _: Request<AnalyzeQueryResponse>) -> Reply<AnalyzeQueryResponse> {
        full_only("RoundTripAnalyzeQuery")
    }

    async fn rerank_and_highlight(&self, _: Request<RerankAndHighlightRequest>) -> Reply<RerankAndHighlightResponse> {
        full_only("RerankAndHighlight")
    }

    async fn round_trip_rerank_and_highlight(
        &self,
        _: Request<RerankAndHighlightResponse>,
    ) -> Reply<RerankAndHighlightResponse> {
        full_only("RoundTripRerankAndHighlight")
    }

    async fn analyze_stream(
        &self,
        _: Request<tonic::Streaming<AnalyzeStreamRequest>>,
    ) -> Reply<Self::AnalyzeStreamStream> {
        full_only("AnalyzeStream")
    }

    async fn analyze_document_progressive(
        &self,
        _: Request<AnalyzePipelineRequest>,
    ) -> Reply<Self::AnalyzeDocumentProgressiveStream> {
        full_only("AnalyzeDocumentProgressive")
    }

    async fn inspect_document_window(&self, _: Request<DocumentWindowRequest>) -> Reply<DocumentWindowResponse> {
        full_only("InspectDocumentWindow")
    }

    async fn list_output_formats(&self, _: Request<ListOutputFormatsRequest>) -> Reply<ListOutputFormatsResponse> {
        full_only("ListOutputFormats")
    }

    async fn format_document(&self, _: Request<FormatDocumentRequest>) -> Reply<FormatDocumentResponse> {
        full_only("FormatDocument")
    }
}
