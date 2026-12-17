use super::*;

async fn serve_relation_models(
    entity_package: PathBuf,
    relation_package: PathBuf,
) -> (Server, AnalysisServiceClient<tonic::transport::Channel>, Vec<BundleCapabilities>) {
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    for (name, path) in [("gliner", &entity_package), ("relations", &relation_package)] {
        client
            .load_bundle(LoadBundleRequest {
                name: name.into(),
                bundle: path.to_string_lossy().into_owned(),
                device: 0,
                sessions: 1,
                precision: 0,
                max_batch: 0,
                max_seq: 0,
                select_device: true,
                device_name: None,
                user: String::new(),
                vocabulary: None,
                accept_licences: Vec::new(),
            })
            .await
            .unwrap();
    }
    let listed = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(listed.bundles.len(), 2);
    for (name, path) in [("gliner", entity_package), ("relations", relation_package)] {
        let bundle = listed.bundles.iter().find(|b| b.name == name).unwrap();
        assert_eq!(bundle.source, Some(common::package_source(&path)), "{name}");
    }
    (server, client, listed.bundles)
}

#[tokio::test]
#[ignore = "requires GLINER_PACKAGE and GLINER2_PACKAGE release candidates"]
async fn entities_and_neural_relations_share_one_graph() {
    let entity_package = turbo_pins::require(std::env::var("GLINER_PACKAGE").expect("GLINER_PACKAGE"));
    let relation_package = turbo_pins::require(std::env::var("GLINER2_PACKAGE").expect("GLINER2_PACKAGE"));
    let (server, mut client, capabilities) = serve_relation_models(entity_package, relation_package).await;
    let text = "Steve Jobs founded Apple in Cupertino. Tim Cook works for Apple.";
    let complete = analyze(
        &mut client,
        AnalyzePipelineRequest {
            doc_id: "entity-relations".into(),
            text: text.into(),
            model: "gliner".into(),
            relation_model: "relations".into(),
            steps: vec![
                "turbo-sentdetect:rules".into(),
                "turbo-tokenize:uax29-untyped".into(),
                "turbo:gliner".into(),
                "turbo:zero-shot-relations".into(),
            ],
            open_span: Some(OpenSpanSchema {
                labels: vec!["person".into(), "organization".into(), "location".into()],
                threshold: Some(0.8),
                nested: false,
                prompts: Vec::new(),
                token_windows: false,
                verify_english_mentions: false,
                ensemble: None,
            }),
            relations: Some(OpenRelationSchema {
                labels: vec![
                    OpenRelationLabel {
                        name: "founded".into(),
                        threshold: None,
                        symmetric: false,
                        domain: vec!["person".into()],
                        range: vec!["organization".into()],
                    },
                    OpenRelationLabel {
                        name: "works for".into(),
                        threshold: None,
                        symmetric: false,
                        domain: vec!["person".into()],
                        range: vec!["organization".into()],
                    },
                    OpenRelationLabel {
                        name: "located in".into(),
                        threshold: None,
                        symmetric: false,
                        domain: vec!["organization".into()],
                        range: vec!["location".into()],
                    },
                ],
                threshold: Some(0.5),
                within_sentence: true,
            }),
            ..Default::default()
        },
    )
    .await;
    let doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    let relations = doc.get::<turbo_relation::Relations>().unwrap();
    assert!(!relations.spans.is_empty(), "no relations: {:?}", complete.layers);
    let edges = doc.get::<turbo_analysis::Edges<Entities, Entities>>().unwrap();
    assert!(!edges.from.is_empty());
    assert!(edges.from.len() <= relations.spans.len());
    doc.get::<Evidence<turbo_relation::Relations>>().unwrap().verify(&doc).unwrap();
    for row in 0..relations.spans.len() {
        let (subject, object, kind, score) = relations.mention(turbo_analysis::Ix::new(row as u32));
        assert!(subject.get() < doc.get::<Entities>().unwrap().len());
        assert!(object.get() < doc.get::<Entities>().unwrap().len());
        assert!(!kind.is_empty());
        assert!((0.0..=1.0).contains(&score));
    }
    let relation_capability = capabilities.iter().find(|c| c.task == "TASK_RELATION").unwrap();
    let provenance = doc.provenance(Key::<turbo_relation::Relations>::DEFAULT.id()).unwrap();
    assert_eq!(provenance.model.as_ref().unwrap().sha256, relation_capability.model.as_ref().unwrap().sha256);
    let echoed = client
        .round_trip_document_graph(DocumentGraphRequest { graph: complete.graph.clone(), pii_output: None })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(echoed.graph, complete.graph);
    server.stop().await;
}
