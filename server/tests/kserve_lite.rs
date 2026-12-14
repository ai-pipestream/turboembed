//! The two server builds over real gRPC (#2428, docs/kserve-lite.md). In
//! both, the capability listing names the methods the server answers and
//! every other method of the protos is UNIMPLEMENTED. In the light build
//! (`--no-default-features --features kserve-lite`) a client embeds over
//! KServe v2, projects the chunks of the graph it built from those vectors,
//! and gets UNIMPLEMENTED naming the build from every full-only call.

#[path = "kserve/mod.rs"]
mod kserve;

use std::path::Path;
use std::time::Duration;

use kserve::*;
use tonic::Code;
use turbo_kserve::Server;
use turbo_kserve::proto::result::CapabilitiesRequest;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;

type Analysis = AnalysisServiceClient<tonic::transport::Channel>;

const ANALYSIS: &str = "/turbo.result.v1.AnalysisService/";

async fn analysis(s: &Server) -> Analysis {
    AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap()
}

/// Every method the server's protos define, as full paths: each
/// `server/proto/*.proto` file's package, services and rpcs.
fn proto_methods() -> Vec<String> {
    let mut out = Vec::new();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("proto");
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "proto") {
            continue;
        }
        let (mut package, mut service) = (String::new(), String::new());
        for line in std::fs::read_to_string(&path).unwrap().lines().map(str::trim) {
            let word = |rest: &str| {
                rest.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')).next().unwrap().to_string()
            };
            if let Some(rest) = line.strip_prefix("package ") {
                package = word(rest);
            } else if let Some(rest) = line.strip_prefix("service ") {
                service = word(rest);
            } else if let Some(rest) = line.strip_prefix("rpc ") {
                out.push(format!("/{package}.{service}/{}", word(rest)));
            }
        }
    }
    out.sort();
    out
}

/// The gRPC status of one empty message POSTed to `path`, when the server
/// ends the call at once; `None` when it accepts the call and starts an
/// answer. A method that is not served ends at once with UNIMPLEMENTED.
async fn immediate_status(sender: &h2::client::SendRequest<bytes::Bytes>, server: &Server, path: &str) -> Option<Code> {
    let mut sender = sender.clone().ready().await.unwrap();
    let request = tonic::codegen::http::Request::builder()
        .method("POST")
        .uri(format!("http://{}{path}", server.local_addr()))
        .header("content-type", "application/grpc")
        .header("te", "trailers")
        .body(())
        .unwrap();
    let (response, mut body) = sender.send_request(request, false).unwrap();
    body.send_data(vec![0, 0, 0, 0, 0].into(), true).unwrap();
    let response = tokio::time::timeout(Duration::from_secs(10), response).await.unwrap().unwrap();
    let status = response.headers().get("grpc-status")?;
    Some(Code::from_bytes(status.as_bytes()))
}

#[tokio::test]
async fn a_method_the_listing_does_not_name_is_unimplemented() {
    let (s, _infer) = serve(1).await;
    let listed = analysis(&s).await.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner().methods;
    assert!(listed.windows(2).all(|w| w[0] < w[1]), "sorted, each once: {listed:?}");
    let all = proto_methods();
    // The scan above read every mounted service: nothing but server
    // reflection is listed that it did not find.
    for m in listed.iter().filter(|m| !m.starts_with("/grpc.reflection.")) {
        assert!(all.contains(m), "{m} is listed and no proto defines it");
    }
    for expected in [
        "/grpc.health.v1.Health/Check",
        "/grpc.reflection.v1.ServerReflection/ServerReflectionInfo",
        "/inference.GRPCInferenceService/ModelInfer",
        "/turbo.result.v1.AnalysisService/Capabilities",
        "/turbo.result.v1.AnalysisService/ProjectChunks",
        "/turbo.training.v1.TurboCatalogService/ListModelCatalog",
    ] {
        assert!(listed.iter().any(|m| m == expected), "{expected} is served by both builds: {listed:?}");
    }
    // No sink receiver is mounted here, and the audit service is one this
    // server calls, never serves.
    for absent in
        ["/turbo.sink.v1.TurboSinkService/StreamDocuments", "/turbo.audit.v1.TurboAuditService/RecordPiiAccess"]
    {
        assert!(all.iter().any(|m| m == absent), "{absent} is a method of the protos");
        assert!(!listed.iter().any(|m| m == absent), "{absent} is not served: {listed:?}");
    }

    let socket = tokio::net::TcpStream::connect(s.local_addr()).await.unwrap();
    let (sender, connection) = h2::client::handshake(socket).await.unwrap();
    let connection = tokio::spawn(connection);
    let mut unlisted = 0;
    for path in &all {
        let status = immediate_status(&sender, &s, path).await;
        if !listed.contains(path) {
            assert_eq!(status, Some(Code::Unimplemented), "{path} is not listed");
            unlisted += 1;
        }
    }
    assert!(unlisted >= 2, "the sink and audit methods at least: {unlisted}");
    // What the listing names has a handler: none of these is refused as
    // unserved. (A listed method can still refuse by configuration: the
    // catalog's are UNIMPLEMENTED naming --catalog-dir on this server.)
    for path in [
        "/grpc.health.v1.Health/Check",
        "/inference.GRPCInferenceService/ServerLive",
        "/turbo.result.v1.AnalysisService/Capabilities",
        "/turbo.result.v1.AnalysisService/ProjectChunks",
    ] {
        assert_ne!(immediate_status(&sender, &s, path).await, Some(Code::Unimplemented), "{path}");
    }
    connection.abort();
    s.stop().await;
}

/// The full build lists every method of the services it mounts.
#[cfg(feature = "full")]
#[tokio::test]
async fn the_full_build_lists_every_mounted_service() {
    let (s, _infer) = serve(1).await;
    let listed = analysis(&s).await.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner().methods;
    let all = proto_methods();
    let mounted = |m: &&String| !m.starts_with("/turbo.sink.v1.") && !m.starts_with("/turbo.audit.v1.");
    let mut want: Vec<String> = all.iter().filter(mounted).cloned().collect();
    want.push("/grpc.reflection.v1.ServerReflection/ServerReflectionInfo".into());
    want.push("/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo".into());
    want.sort();
    assert_eq!(listed, want);
    assert!(listed.iter().filter(|m| m.starts_with(ANALYSIS)).count() > 20, "{listed:?}");
    s.stop().await;

    // With a sink receiver mounted, its one method is listed too.
    let serve = turbo_kserve::Serve {
        sink_receiver: Some(turbo_kserve::sink::SinkReceiver::new(|_| {})),
        ..Default::default()
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model(&tiny(), 1)], MAX, serve).await.unwrap();
    let listed = analysis(&s).await.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner().methods;
    assert!(listed.iter().any(|m| m == "/turbo.sink.v1.TurboSinkService/StreamDocuments"), "{listed:?}");
    s.stop().await;
}

#[cfg(not(feature = "full"))]
mod light {
    use tonic::Request;
    use turbo_analysis::export::export;
    use turbo_analysis::{Document, Ix, IxRange, Key, ModelRef, Provenance, Span, Spans, ViewId};
    use turbo_analysis_layers::{Chunks, Cut, Sentences, Vectors};
    use turbo_kserve::proto::result::{
        AnalyzePipelineRequest, DocumentGraphRequest, LoadBundleRequest, OffsetMode, ProjectChunksRequest,
    };
    use turbo_kserve::results::codecs::codecs;

    use super::*;

    const SENTENCES: [&str; 3] =
        ["The harbour ferry leaves at dawn. ", "Rates rose by a quarter point. ", "The central bank left rates alone."];

    const QUERY: &str = "what did the central bank do with rates";

    /// One level 0 chunk per sentence with `rows` as their vectors, made
    /// by `model`: the graph a pipeline builds from its own ModelInfer
    /// answers.
    fn graph(rows: &[Vec<f32>], model: ModelRef) -> Vec<u8> {
        let text: String = SENTENCES.concat();
        let mut doc = Document::new(text.as_str());
        let (mut sentences, mut chunks) = (Spans::new(ViewId::SOURCE), Spans::<Chunks>::new(ViewId::SOURCE));
        let mut at = 0u32;
        for s in SENTENCES {
            let span = Span::new(at, at + s.trim_end().len() as u32);
            sentences.push(span);
            chunks.push(span);
            at += s.len() as u32;
        }
        doc.add(&Key::DEFAULT, Sentences { spans: sentences }, Provenance::by("test")).unwrap();
        let n = SENTENCES.len();
        let chunks = Chunks {
            spans: chunks,
            level: vec![0; n],
            parent: vec![None; n],
            sentences: (0..n as u32).map(|i| IxRange::new(i, i + 1)).collect(),
            cut: vec![Cut::DocumentStart; n],
            cost: vec![0; n],
            model_tokens: vec![8; n],
            over_budget: vec![false; n],
            prompt_overhead: 2,
        };
        doc.add(&Key::DEFAULT, chunks, Provenance::by("test")).unwrap();
        let data: Vec<f32> = rows.iter().flatten().copied().collect();
        let vectors = Vectors::<Chunks>::new(rows[0].len() as u32, data, Vec::<Ix<Chunks>>::new(), model);
        doc.add(&Key::DEFAULT, vectors, Provenance::by("test")).unwrap();
        export(&doc, codecs()).unwrap().to_bytes().unwrap()
    }

    #[tokio::test]
    async fn the_light_server_embeds_projects_chunks_and_refuses_the_rest() {
        let (s, mut infer) = serve(1).await;
        let mut c = analysis(&s).await;
        let listed = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();

        // The listing tells a client which build it reached: of the
        // analysis service only these two, and no full-only service.
        let analysis_methods: Vec<&str> = listed.methods.iter().filter_map(|m| m.strip_prefix(ANALYSIS)).collect();
        assert_eq!(analysis_methods, ["Capabilities", "ProjectChunks"]);
        for prefix in ["/turbo.search.v1.", "/turbo.vocabulary.v1.", "/turbo.sink.v1.", "/turbo.audit.v1."] {
            assert!(!listed.methods.iter().any(|m| m.starts_with(prefix)), "{prefix}: {:?}", listed.methods);
        }
        assert!(!listed.methods.iter().any(|m| m.contains("TurboTrainingService")), "{:?}", listed.methods);
        assert_eq!(listed.methods.iter().filter(|m| m.contains("TurboCatalogService")).count(), 14);
        assert!(listed.profiles.is_empty());
        assert_eq!(listed.server.unwrap().stream, None);
        let bundle = listed.bundles.iter().find(|b| b.name == NAME).unwrap();
        assert_eq!(bundle.task, "TASK_EMBED");
        assert!(bundle.head_steps.is_empty() && bundle.vocabulary.is_none());
        let m = bundle.model.clone().unwrap();
        let model = ModelRef { id: m.id, revision: m.revision, sha256: m.sha256 };

        // Embed over KServe v2, then project the chunks of the graph built
        // from those vectors, with a query the server embeds itself.
        let rows = embed(&mut infer, with(texts(&SENTENCES), "normalize", st("NORMALIZE_L2"))).await;
        assert_eq!(rows.len(), SENTENCES.len());
        let request = ProjectChunksRequest {
            graph: graph(&rows, model),
            offsets: OffsetMode::Utf8 as i32,
            pca_dims: 2,
            query: Some(QUERY.into()),
            ..Default::default()
        };
        let out = c.project_chunks(request).await.unwrap().into_inner();
        let projection = out.projection.unwrap();
        assert_eq!(projection.points.len(), SENTENCES.len());
        let query = out.query.unwrap();
        assert_eq!(query.model_name, NAME);
        // The cosines are the ones a client gets from its own ModelInfer
        // vector of the query against the rows it stored.
        let asked = with(with(texts(&[QUERY]), "prompt_role", st("PROMPT_QUERY")), "normalize", st("NORMALIZE_L2"));
        let asked = embed(&mut infer, asked).await;
        let want: Vec<f32> = rows.iter().map(|row| row.iter().zip(&asked[0]).map(|(a, b)| a * b).sum()).collect();
        assert_eq!(query.cosines.len(), want.len());
        for (got, want) in query.cosines.iter().zip(&want) {
            assert!((got - want).abs() < 1e-4, "{:?} against {want:?}", query.cosines);
        }
        assert!(want.iter().any(|c| (c - want[0]).abs() > 1e-3), "the rows differ: {want:?}");

        // Every other call of the analysis service names the build.
        let e = c.analyze_document_progressive(AnalyzePipelineRequest::default()).await.unwrap_err();
        assert_eq!(e.code(), Code::Unimplemented);
        assert_eq!(
            e.message(),
            "AnalyzeDocumentProgressive is not served by the kserve-lite build; it needs the full turbo-kserve"
        );
        let e = c.round_trip_document_graph(DocumentGraphRequest::default()).await.unwrap_err();
        assert_eq!(e.code(), Code::Unimplemented);
        assert!(e.message().starts_with("RoundTripDocumentGraph is not served by the kserve-lite build"), "{e:?}");
        let e = c.load_bundle(LoadBundleRequest::default()).await.unwrap_err();
        assert_eq!(e.code(), Code::Unimplemented);
        assert!(e.message().starts_with("LoadBundle is not served by the kserve-lite build"), "{e:?}");
        let e = c.analyze_stream(Request::new(tokio_stream::empty())).await.unwrap_err();
        assert_eq!(e.code(), Code::Unimplemented);
        assert!(e.message().starts_with("AnalyzeStream is not served by the kserve-lite build"), "{e:?}");
        s.stop().await;
    }

    /// The services the light build does not mount answer UNIMPLEMENTED
    /// from gRPC itself, over the generated clients a full server's
    /// callers use.
    #[tokio::test]
    async fn the_unmounted_services_are_unimplemented_for_their_own_clients() {
        use turbo_kserve::proto::search::turbo_search_service_client::TurboSearchServiceClient;
        use turbo_kserve::proto::search::{ListIndexesRequest, SearchRequest};
        use turbo_kserve::proto::training::ListTeachersRequest;
        use turbo_kserve::proto::training::turbo_training_service_client::TurboTrainingServiceClient;
        use turbo_kserve::proto::vocabulary::ListDictionariesRequest;
        use turbo_kserve::proto::vocabulary::turbo_vocabulary_service_client::TurboVocabularyServiceClient;

        let (s, _infer) = serve(1).await;
        let endpoint = format!("http://{}", s.local_addr());
        let mut search = TurboSearchServiceClient::connect(endpoint.clone()).await.unwrap();
        assert_eq!(search.list_indexes(ListIndexesRequest {}).await.unwrap_err().code(), Code::Unimplemented);
        assert_eq!(search.search(SearchRequest::default()).await.unwrap_err().code(), Code::Unimplemented);
        let mut vocabulary = TurboVocabularyServiceClient::connect(endpoint.clone()).await.unwrap();
        let e = vocabulary.list_dictionaries(ListDictionariesRequest::default()).await.unwrap_err();
        assert_eq!(e.code(), Code::Unimplemented);
        let mut training = TurboTrainingServiceClient::connect(endpoint).await.unwrap();
        assert_eq!(training.list_teachers(ListTeachersRequest {}).await.unwrap_err().code(), Code::Unimplemented);
        s.stop().await;
    }

    /// A directory holding `files` and nothing else, removed when dropped.
    fn package(name: &str, files: &[&str]) -> turbo_scratch::Scratch {
        let dir = std::env::temp_dir().join(format!("turbo-light-package-{}-{name}", std::process::id()));
        let dir = turbo_scratch::Scratch::at(dir);
        std::fs::create_dir_all(dir.path()).unwrap();
        for f in files {
            let path = dir.path().join(f);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"{}").unwrap();
        }
        dir
    }

    /// The start error of a light server given `dir` as its one model.
    async fn load_error(dir: &Path) -> String {
        let s =
            Server::start("127.0.0.1:0".parse().unwrap(), vec![model(dir, 1)], MAX, Default::default()).await.unwrap();
        let e = s.load().await.unwrap_err();
        s.stop().await;
        e
    }

    /// A GLiNER, GLiNER2 or GLiREL package is refused by the build's name,
    /// as a full-only flag is; a directory that is none of them still has
    /// no bundle.
    #[tokio::test]
    async fn a_package_of_a_full_only_head_is_refused_naming_the_build() {
        let gliner = package("gliner", &["gliner.json"]);
        let gliner2 = package("gliner2", &["added_tokens.json", "encoder/deberta.json"]);
        let glirel = package("glirel", &["glirel.json", "added_tokens.json", "encoder/deberta.json"]);
        let hybrid = package("hybrid", &["manifest.json", "gliner.json"]);
        let cases: [(&turbo_scratch::Scratch, &str, &str); 4] = [
            (&gliner, "a GLiNER package", "a GLiNER2 package"),
            (&gliner2, "a GLiNER2 package", "a GLiNER package"),
            (&glirel, "a GLiREL package", "a GLiNER2 package"),
            (&hybrid, "a GLiNER package", "a GLiNER2 package"),
        ];
        for (dir, kind, other) in cases {
            let e = load_error(dir.path()).await;
            assert!(e.contains("TURBO_E_UNSUPPORTED_TASK"), "{e}");
            assert!(e.contains("the kserve-lite build does not serve this; it needs the full turbo-kserve"), "{e}");
            assert!(e.contains(kind) && !e.contains(other), "expected {kind} and not {other}: {e}");
            assert!(e.contains(dir.path().to_str().unwrap()), "{e}");
        }
        // Half a GLiNER2 package is no package, and nothing is no bundle.
        for files in [&["encoder/deberta.json"][..], &[]] {
            let dir = package(&format!("none-{}", files.len()), files);
            let e = load_error(dir.path()).await;
            assert!(e.contains("TURBO_E_BUNDLE_NOT_FOUND") && e.contains("no manifest.json"), "{e}");
            assert!(!e.contains("kserve-lite"), "{e}");
        }
    }
}
