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
    for (member, votes, code, expected) in [
        ("second", 0, tonic::Code::InvalidArgument, "min_votes must be between one and the number of models"),
        ("second", 3, tonic::Code::InvalidArgument, "min_votes must be between one and the number of models"),
        ("alias", 2, tonic::Code::InvalidArgument, "duplicate entity voter: alias"),
        ("sealed", 2, tonic::Code::InvalidArgument, "duplicate entity voter: sealed"),
        ("gliner", 1, tonic::Code::InvalidArgument, "duplicate entity voter: gliner"),
        ("absent", 1, tonic::Code::NotFound, "no model absent is served here"),
    ] {
        let message = refusal_with(&mut client, make(member, votes), code).await;
        assert!(message.contains(expected), "{member} ({votes}): expected {expected:?} in {message:?}");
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

const VOTERS: [&str; 8] = [
    "ner-voter-1",
    "ner-voter-2",
    "ner-voter-3",
    "ner-voter-4",
    "ner-voter-5",
    "ner-voter-6",
    "ner-voter-7",
    "ner-voter-8",
];

/// The request's refusal, whether at the call or on the stream, pinning its gRPC status code.
async fn refusal_with(
    client: &mut AnalysisServiceClient<tonic::transport::Channel>,
    req: AnalyzePipelineRequest,
    code: tonic::Code,
) -> String {
    let status = match client.analyze_document_progressive(req).await {
        Err(err) => err,
        Ok(reply) => reply.into_inner().message().await.unwrap_err(),
    };
    assert_eq!(status.code(), code, "{status}");
    status.message().to_owned()
}

/// The request's `InvalidArgument` refusal, whether at the call or on the stream.
async fn refusal(client: &mut AnalysisServiceClient<tonic::transport::Channel>, req: AnalyzePipelineRequest) -> String {
    refusal_with(client, req, tonic::Code::InvalidArgument).await
}

#[tokio::test]
async fn two_to_eight_checkpoints_vote_and_the_quorum_drops_lone_mentions() {
    let (_server, mut client, _) = serve().await;
    let path = package();
    let scratch =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("gliner-quorum-test-{}", std::process::id())));
    std::fs::create_dir_all(scratch.path()).unwrap();
    let heads = std::fs::read(path.join("heads.safetensors")).unwrap();
    // The fixture's heads on an encoder with every weight negated: another
    // checkpoint by its encoder alone, and one that disagrees with the fixture.
    let mut encoder = std::fs::read(path.join("encoder/weights.safetensors")).unwrap();
    let data = 8 + u64::from_le_bytes(encoder[..8].try_into().unwrap()) as usize;
    for sign in encoder[data..].iter_mut().skip(3).step_by(4) {
        *sign ^= 0x80;
    }
    turbo_gliner::package::Manifest::write_tuned_encoder(&path, &scratch.join("negated"), &heads, &encoder).unwrap();
    let mut voters = vec!["negated".to_string()];
    // Six more checkpoints by their heads alone, for eight voters in all.
    for i in 1..=6 {
        let mut tuned = heads.clone();
        let at = tuned.len() - 4 * i;
        tuned[at] ^= 1;
        turbo_gliner::package::Manifest::write_tuned(&path, &scratch.join(format!("head-{i}")), &tuned).unwrap();
        voters.push(format!("head-{i}"));
    }
    for name in &voters {
        let bundle = scratch.join(name).display().to_string();
        let load =
            LoadBundleRequest { name: name.clone(), bundle, select_device: true, sessions: 1, ..Default::default() };
        client.load_bundle(load).await.unwrap();
    }
    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let digest = |name: &str| caps.bundles.iter().find(|b| b.name == name).unwrap().checkpoint_sha256.clone();
    assert_ne!(digest("gliner"), digest("negated"));

    let make = |others: &[String], min_votes| {
        let mut req = request("Alice met Bob in London.", true);
        req.open_span.as_mut().unwrap().ensemble =
            Some(EntityEnsemble { additional_models: others.to_vec(), min_votes });
        req
    };
    assert!(refusal(&mut client, make(&[], 1)).await.contains("two to eight"));
    let nine = [voters.clone(), vec!["absent".into()]].concat();
    assert!(refusal(&mut client, make(&nine, 1)).await.contains("two to eight"));

    // Each consensus mention has at least min_votes distinct voters behind it.
    let mut consensus = Vec::new();
    for (others, min_votes) in [(&voters[..1], 1), (&voters[..1], 2), (&voters[..2], 2), (&voters[..], 8)] {
        let result = analyze(&mut client, make(others, min_votes)).await;
        let doc = import(&DocumentGraph::from_bytes(&result.graph).unwrap(), codecs()).unwrap();
        for name in VOTERS.into_iter().take(others.len() + 1) {
            doc.require(&Key::<Entities>::named(name)).unwrap();
        }
        let evidence = doc.require(&Key::<Evidence<Entities>>::DEFAULT).unwrap();
        evidence.verify(&doc).unwrap();
        let entities = doc.require(&Key::<Entities>::DEFAULT).unwrap();
        let votes: Vec<usize> = (0..entities.len())
            .map(|i| evidence.support_of(i).iter().map(|s| s.layer).collect::<std::collections::BTreeSet<_>>().len())
            .collect();
        assert!(votes.iter().all(|&n| n >= min_votes as usize), "{min_votes}: {votes:?}");
        consensus.push(votes);
    }
    // The two voters disagree, so one vote keeps a mention that two drop.
    assert!(consensus[0].contains(&1), "{:?}", consensus[0]);
    assert!(consensus[1].len() < consensus[0].len(), "{consensus:?}");
    // With three voters (gliner, negated, head-1) and min_votes = 2, a non-unanimous
    // quorum keeps mentions backed by two voters rather than requiring all three.
    assert!(consensus[2].contains(&2), "{:?}", consensus[2]);
}
