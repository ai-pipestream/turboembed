//! The evidence store over a restart, through the library and through the
//! server binary's own flags, and the failures the status reports.

use std::path::Path;

use tonic::transport::Channel;
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::ontology::turbo_ontology_trainer_service_client::TurboOntologyTrainerServiceClient;
use turbo_kserve::proto::ontology::{
    ConfigureOntologyEvidenceRequest, GetVocabularyEvidenceStatusRequest, OntologyTrainerConfig, PiiFilterConfig,
    VocabularyEvidenceStatus,
};
use turbo_kserve::proto::sink::DocumentSinkItem;
use turbo_kserve::proto::sink::turbo_sink_service_client::TurboSinkServiceClient;
use turbo_kserve::{Serve, Server};

use super::helpers::build_ingested_graph;

const TEXT: &str = "Each string inverter converts power near the feeder busbar.";

pub(super) fn scratch(tag: &str) -> turbo_scratch::Scratch {
    let dir = std::env::temp_dir().join(format!("ontology-kept-{tag}-{}", std::process::id()));
    turbo_scratch::Scratch::at(dir)
}

pub(super) async fn trainer(dir: &Path) -> (Server, String) {
    let serve = Serve {
        admin: true,
        ontology_trainer_sink: true,
        ontology_trainer_dir: Some(dir.to_path_buf()),
        ..Serve::default()
    };
    let server = Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, serve).await.unwrap();
    let uri = format!("http://{}", server.local_addr());
    (server, uri)
}

/// Streams `n` documents the store does not hold yet, with two entities each,
/// to the sink at `uri`.
pub(super) async fn feed(uri: &str, n: u64) {
    let entities = [("string inverter", "INVERTER"), ("feeder busbar", "BUSBAR")];
    let graph = build_ingested_graph(TEXT, &entities, None, None);
    let held = status(uri).await.documents_ingested;
    let items: Vec<_> = (0..n)
        .map(|i| DocumentSinkItem {
            sequence: i,
            doc_id: format!("doc-{}", held + i),
            graph: graph.clone(),
            ..Default::default()
        })
        .collect();
    let mut sink = TurboSinkServiceClient::connect(uri.to_owned()).await.unwrap();
    let summary = sink.stream_documents(tokio_stream::iter(items)).await.unwrap().into_inner();
    assert_eq!((summary.accepted_count, summary.rejected_count), (n, 0), "{:?}", summary.errors);
}

pub(super) async fn client(uri: &str) -> TurboOntologyTrainerServiceClient<Channel> {
    TurboOntologyTrainerServiceClient::connect(uri.to_owned()).await.unwrap()
}

pub(super) async fn status(uri: &str) -> VocabularyEvidenceStatus {
    let reply = client(uri).await.get_vocabulary_evidence_status(GetVocabularyEvidenceStatusRequest {}).await;
    reply.unwrap().into_inner().status.expect("a status")
}

#[tokio::test]
async fn a_server_started_again_on_its_directory_has_every_document() {
    let dir = scratch("library");
    let (server, uri) = trainer(dir.path()).await;
    let filter = PiiFilterConfig {
        enabled: false,
        global_permission_ref: Some("consent-all".into()),
        allowed_kinds: Vec::new(),
    };
    let request = ConfigureOntologyEvidenceRequest { pii_filter: Some(filter), ..Default::default() };
    client(&uri).await.configure_ontology_evidence(request).await.unwrap();
    feed(&uri, 7).await;
    let before = status(&uri).await;
    assert_eq!(before.documents_ingested, 7);
    assert!(before.distinct_terms >= 2, "the two entities are terms: {before:?}");
    server.stop().await;

    let (server, uri) = trainer(dir.path()).await;
    assert_eq!(status(&uri).await, before, "the store, its version and its filter are back");
    feed(&uri, 1).await;
    assert_eq!(status(&uri).await.documents_ingested, 8);
    server.stop().await;
}

#[tokio::test]
async fn the_status_says_why_a_save_or_an_automatic_run_failed() {
    let dir = scratch("failures");
    let (server, uri) = trainer(dir.path()).await;
    let mut ontology = client(&uri).await;
    let every_document = || ConfigureOntologyEvidenceRequest {
        auto_train_document_interval: 1,
        auto_train_model: Some("not-loaded".into()),
        auto_train_config: Some(OntologyTrainerConfig {
            scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    // The name the snapshot is written under first is taken by a directory.
    let taken = dir.join("evidence.tevs.tmp");
    std::fs::create_dir(&taken).unwrap();
    let configured = ontology.configure_ontology_evidence(every_document()).await.unwrap().into_inner().status.unwrap();
    assert!(configured.snapshot_error.is_some(), "the change is not on disk: {configured:?}");
    assert_eq!(configured.auto_train_error, None);

    feed(&uri, 1).await;
    let began = std::time::Instant::now();
    while status(&uri).await.auto_train_error.is_none() && began.elapsed().as_secs() < 60 {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let after = status(&uri).await;
    assert_eq!((after.documents_ingested, after.revisions_count), (1, 0));
    let error = after.auto_train_error.expect("the run over a model that is not loaded failed");
    assert!(error.contains("not-loaded"), "{error}");

    std::fs::remove_dir(&taken).unwrap();
    let again = ontology.configure_ontology_evidence(every_document()).await.unwrap().into_inner().status.unwrap();
    assert_eq!((again.snapshot_error, again.auto_train_error), (None, None));
    server.stop().await;
}

/// The shipped server: `--ontology-trainer-sink` feeds the store and
/// `--ontology-trainer-dir` keeps it, and a SIGTERM loses nothing.
#[cfg(unix)]
#[tokio::test]
async fn the_server_binary_serves_the_sink_and_keeps_the_store() {
    let dir = scratch("binary");
    let store = dir.join("made/by/the/server");
    let first = Trainer::start(&store);
    feed(&first.uri, 5).await;
    let before = status(&first.uri).await;
    assert_eq!(before.documents_ingested, 5);
    first.terminate().await;
    let second = Trainer::start(&store);
    assert_eq!(status(&second.uri).await, before);
    second.terminate().await;
}

/// The binary running as an ontology trainer; killed if a test fails.
#[cfg(unix)]
struct Trainer {
    child: std::process::Child,
    uri: String,
    /// Kept open: the server writes to it until it exits.
    stderr: std::io::BufReader<std::process::ChildStderr>,
}

#[cfg(unix)]
impl Trainer {
    fn start(store: &Path) -> Self {
        use std::io::BufRead;
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_turbo-kserve"))
            .args(["--listen", "127.0.0.1:0", "--admin", "--ontology-trainer-sink", "--ontology-trainer-dir"])
            .arg(store)
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let stderr = std::io::BufReader::new(child.stderr.take().unwrap());
        // Made before anything can fail, so a failed start leaves no server.
        let mut trainer = Self { child, uri: String::new(), stderr };
        let mut said = String::new();
        while !said.ends_with("turbo-kserve: ready\n") {
            let mut line = String::new();
            assert!(trainer.stderr.read_line(&mut line).unwrap() > 0, "the server did not start: {said}");
            if let Some(addr) = line.trim().strip_prefix("turbo-kserve: listening on ") {
                trainer.uri = format!("http://{addr}");
            }
            said.push_str(&line);
        }
        trainer
    }

    /// Stops the server as an operator does and waits for it, off the test's
    /// thread: the clients' connections close on that one.
    async fn terminate(mut self) {
        let stopped = tokio::task::spawn_blocking(move || {
            use std::io::Read;
            let pid = self.child.id().to_string();
            assert!(std::process::Command::new("kill").args(["-TERM", &pid]).status().unwrap().success());
            let mut said = String::new();
            self.stderr.read_to_string(&mut said).unwrap();
            assert!(self.child.wait().unwrap().success(), "{said}");
        });
        stopped.await.unwrap();
    }
}

#[cfg(unix)]
impl Drop for Trainer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
