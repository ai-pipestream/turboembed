use super::*;

#[tokio::test]
async fn ensemble_preserves_named_predictions_and_native_votes() {
    let (_server, mut client, _) = serve().await;
    let path = package();
    let scratch =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("gliner-voter-test-{}", std::process::id())));
    std::fs::create_dir_all(scratch.path()).unwrap();
    let dest = scratch.join("second");
    let mut heads = std::fs::read(path.join("heads.safetensors")).unwrap();
    let offset = heads.len() - 4;
    heads[offset] ^= 1;
    turbo_gliner::package::Manifest::write_tuned(&path, &dest, &heads).unwrap();
    for (name, bundle) in [("second", dest), ("alias", path), ("sealed", fixture::package_with_core())] {
        client
            .load_bundle(LoadBundleRequest {
                name: name.into(),
                bundle: bundle.display().to_string(),
                select_device: true,
                sessions: 1,
                ..Default::default()
            })
            .await
            .unwrap();
    }

    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let by_name = |name| caps.bundles.iter().find(|b| b.name == name).unwrap();
    assert_ne!(by_name("gliner").model.as_ref().unwrap().sha256, by_name("sealed").model.as_ref().unwrap().sha256);
    assert!(!by_name("gliner").checkpoint_sha256.is_empty());
    assert_eq!(by_name("gliner").checkpoint_sha256, by_name("sealed").checkpoint_sha256);

    let make = |second: &str, min_votes| {
        let mut req = request("Alice met Bob in London.", true);
        req.open_span.as_mut().unwrap().ensemble =
            Some(EntityEnsemble { additional_models: vec![second.into()], min_votes });
        req
    };
    for (member, votes) in [("second", 0), ("second", 3), ("alias", 2), ("sealed", 2), ("gliner", 1), ("absent", 1)] {
        let error = match client.analyze_document_progressive(make(member, votes)).await {
            Err(err) => err,
            Ok(reply) => reply.into_inner().message().await.unwrap_err(),
        };
        assert!(matches!(error.code(), tonic::Code::InvalidArgument | tonic::Code::NotFound), "{error}");
    }
    let result = analyze(&mut client, make("second", 2)).await;
    let doc = import(&DocumentGraph::from_bytes(&result.graph).unwrap(), codecs()).unwrap();
    for name in ["ner-voter-1", "ner-voter-2"] {
        let entities = Key::<Entities>::named(name);
        let decisions = Key::<turbo_gliner::Decisions>::named(name);
        let count = doc.require(&entities).unwrap().len();
        assert!(count > 0);
        assert_eq!(doc.require(&decisions).unwrap().len(), count);
        assert!(doc.made_on(decisions.id()).contains(&entities.id()));
        doc.require(&Key::<Evidence<Entities>>::named(name)).unwrap().verify(&doc).unwrap();
    }
    let entities = doc.require(&Key::<Entities>::DEFAULT).unwrap();
    assert!(!entities.spans.is_empty());
    let evidence = doc.require(&Key::<Evidence<Entities>>::DEFAULT).unwrap();
    evidence.verify(&doc).unwrap();
    for i in 0..entities.len() {
        assert!(evidence.support_of(i).len() >= 2);
    }
}
