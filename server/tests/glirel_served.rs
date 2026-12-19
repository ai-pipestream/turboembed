//! Serving GLiREL relation packages (`glirel.json`) in `turbo-kserve` on CPU
//! and on GPU devices (`device=cuda:0`, `device=select`), including
//! `AnalyzeDocumentProgressive` (`turbo:zero-shot-relations`), `Capabilities`,
//! `ModelMetadata`, prompt/word capacity refusals, legacy CPU fallback, and
//! CPU vs CUDA parity on sealed packages.

#![cfg(feature = "full")]

#[path = "common/mod.rs"]
mod common;
#[path = "glirel_progressive/fixture.rs"]
mod fixture;
#[path = "glirel_progressive/support.rs"]
mod support;

use tonic::Code;
use turbo::sentencepiece::SentencePiece;
use turbo_analysis::{Evidence, Key};
use turbo_analysis_layers::Entities;
use turbo_kserve::api::{TURBO_E_CAPACITY, TURBO_E_UNSUPPORTED_OPTION, version};
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::ModelMetadataRequest;
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::*;
use turbo_kserve::{Serve, Server};
use turbo_relation::Relations;
use turbo_relation::glirel::prompt;
use turbo_scratch::Scratch;

use support::{device_available, extract_rows, graph, label, run_relations};

const TEXT: &str = "Jobs founded Apple in Cupertino. Cook works for Apple.";

fn initial_graph() -> Vec<u8> {
    let tokens =
        [(0, 4), (5, 12), (13, 18), (19, 21), (22, 31), (31, 32), (33, 37), (38, 43), (44, 47), (48, 53), (53, 54)];
    let mentions = [
        (0, 4, 0, 1, "PERSON"),
        (13, 18, 2, 3, "ORG"),
        (22, 31, 4, 5, "LOC"),
        (33, 37, 6, 7, "PERSON"),
        (48, 53, 9, 10, "ORG"),
    ];
    graph(TEXT, &[(0, 32), (33, 54)], &tokens, &mentions)
}

#[tokio::test]
async fn seeded_glirel_relations_round_trip_through_the_real_server() {
    let pkg = fixture::package_with_core();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);

    let loaded = client
        .load_bundle(LoadBundleRequest {
            name: "glirel".into(),
            bundle: pkg.to_string_lossy().into_owned(),
            sessions: 1,
            select_device: true,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .capabilities
        .unwrap();
    assert_eq!(loaded.task, "TASK_RELATION");
    assert_eq!(loaded.head_steps, ["turbo:zero-shot-relations"]);
    assert_eq!((loaded.context_limit, loaded.truncate_limit), (128, 0));
    assert_eq!(loaded.source, Some(common::package_source(&pkg)));
    let schema = loaded.schema.as_ref().expect("relation schema limits");
    assert_eq!((schema.max_text_bytes, schema.max_prompt_subwords, schema.max_words), (0, 128, 512));

    let listed = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(listed.bundles[0].schema, loaded.schema);

    let labels =
        vec![label("founded", "PERSON", "ORG"), label("located in", "ORG", "LOC"), label("works for", "PERSON", "ORG")];
    let (failures, complete) = run_relations(&mut client, "glirel", initial_graph(), labels, 0.0, true).await;
    assert!(failures.is_empty(), "{failures:?}");
    let (doc, rows) = extract_rows(&complete.graph);
    assert_eq!(rows.len(), 5, "{rows:?}");
    for (s, o, kind) in
        [(0, 1, "founded"), (0, 1, "works for"), (1, 2, "located in"), (3, 4, "founded"), (3, 4, "works for")]
    {
        assert!(rows.iter().any(|r| (r.0, r.1, r.2.as_str()) == (s, o, kind)));
    }
    let edges = doc.get::<turbo_analysis::Edges<Entities, Entities>>().unwrap();
    assert_eq!(edges.from.len(), 5);
    let provenance = doc.provenance(Key::<Relations>::DEFAULT.id()).unwrap();
    assert_eq!(provenance.model.as_ref().unwrap().sha256, loaded.model.unwrap().sha256);
    assert!(provenance.execution.is_some(), "sealed GLiREL package records execution provenance");
    doc.get::<Evidence<Relations>>().unwrap().verify(&doc).unwrap();

    // Round-trip and UTF-16 typed document inspection.
    let echoed = client
        .round_trip_document_graph(DocumentGraphRequest { graph: complete.graph.clone(), pii_output: None })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(echoed.graph, complete.graph);
    let inspected = client
        .inspect_document_graph(InspectDocumentGraphRequest {
            graph: complete.graph.to_vec(),
            offsets: OffsetMode::Utf16 as i32,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(inspected.layers.iter().any(|l| l.id == "turbo:relations" && l.annotations.len() == 5));

    // Partial-word mention ("obs", bytes 1..4) scores 0.0 and produces no edge above 1e-6.
    let partial_graph = graph(
        TEXT,
        &[(0, 32), (33, 54)],
        &[(0, 4), (5, 12), (13, 18), (19, 21), (22, 31), (31, 32), (33, 37), (38, 43), (44, 47), (48, 53), (53, 54)],
        &[(1, 4, 0, 1, "PERSON"), (13, 18, 2, 3, "ORG")],
    );
    let (failures, partial_done) =
        run_relations(&mut client, "glirel", partial_graph, vec![label("founded", "PERSON", "ORG")], 1e-6, true).await;
    assert!(failures.is_empty());
    let (_, partial_rows) = extract_rows(&partial_done.graph);
    assert!(partial_rows.is_empty(), "partial-word mention must score 0 in GLiREL: {partial_rows:?}");

    server.stop().await;
}

#[tokio::test]
async fn glirel_prompt_and_word_limits_report_capacity_on_overflow() {
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-glirel-limits-{}", std::process::id())));
    let short_words_pkg = scratch.join("short-words");
    fixture::write_sealed(&short_words_pkg, "Apache-2.0", 128, 6);

    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let cpu_dev = Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 });
    for (name, path) in [("seq-128", fixture::package_with_core()), ("words-6", short_words_pkg)] {
        client
            .load_bundle(LoadBundleRequest {
                name: name.into(),
                bundle: path.to_string_lossy().into_owned(),
                sessions: 1,
                device_name: cpu_dev,
                ..Default::default()
            })
            .await
            .unwrap();
    }

    let spm_bytes = std::fs::read(fixture::package_with_core().join("encoder-bundle/spm.model")).unwrap();
    let tokenizer = SentencePiece::parse(&spm_bytes).unwrap();
    let relation = "founded";
    let prompt_len = |t: &str| prompt::build(&tokenizer, &fixture::SPECIALS, t, &[relation]).unwrap().ids.len();
    let make_padded = |fill: usize| {
        let t = format!("Jobs founded Apple{}.", " and".repeat(fill));
        let end = t.len() as u32;
        let mut toks = vec![(0, 4), (5, 12), (13, 18)];
        toks.extend((0..fill as u32).map(|i| (19 + 4 * i, 22 + 4 * i)));
        toks.push((end - 1, end));
        (t.clone(), graph(&t, &[(0, end)], &toks, &[(0, 4, 0, 1, "PERSON"), (13, 18, 2, 3, "ORG")]))
    };
    let overhead = prompt_len(&make_padded(0).0);

    let (ok_t, ok_g) = make_padded(128 - overhead);
    assert_eq!(prompt_len(&ok_t), 128);
    let (failures, _) =
        run_relations(&mut client, "seq-128", ok_g, vec![label(relation, "PERSON", "ORG")], 0.0, true).await;
    assert!(failures.is_empty(), "{failures:?}");

    let (over_t, over_g) = make_padded(129 - overhead);
    assert_eq!(prompt_len(&over_t), 129);
    let (failures, _) =
        run_relations(&mut client, "seq-128", over_g, vec![label(relation, "PERSON", "ORG")], 0.0, true).await;
    assert_eq!(failures.len(), 1);
    let wire = failures[0].failure.as_ref().unwrap();
    assert_eq!(wire.turbo_code, TURBO_E_CAPACITY);
    assert!(wire.message.contains("encoder max_sequence 128, got 129"), "{}", wire.message);

    let (_, g6) = make_padded(2);
    let (failures, _) =
        run_relations(&mut client, "words-6", g6, vec![label(relation, "PERSON", "ORG")], 0.0, true).await;
    assert!(failures.is_empty(), "{failures:?}");

    let (_, g7) = make_padded(3);
    let (failures, _) =
        run_relations(&mut client, "words-6", g7, vec![label(relation, "PERSON", "ORG")], 0.0, true).await;
    assert_eq!(failures.len(), 1);
    let wire = failures[0].failure.as_ref().unwrap();
    assert_eq!(wire.turbo_code, TURBO_E_CAPACITY);
    assert!(wire.message.contains("glirel max_len"), "{}", wire.message);

    server.stop().await;
}

#[tokio::test]
async fn unsealed_glirel_package_serves_on_cpu_and_refuses_explicit_accelerator() {
    let unsealed = fixture::package();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();

    if let Some((_, ord, _)) = device_available("cuda") {
        let err = client
            .load_bundle(LoadBundleRequest {
                name: "unsealed-cuda".into(),
                bundle: unsealed.to_string_lossy().into_owned(),
                sessions: 1,
                device_name: Some(DeviceName { backend: DeviceBackend::Cuda as i32, ordinal: ord }),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(common::refusal(&err), (Code::Unimplemented, TURBO_E_UNSUPPORTED_OPTION));
        assert!(err.message().contains("no encoder-bundle artifact for cuda"), "{err:?}");
    }

    let loaded = client
        .load_bundle(LoadBundleRequest {
            name: "unsealed-select".into(),
            bundle: unsealed.to_string_lossy().into_owned(),
            sessions: 1,
            select_device: true,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .capabilities
        .unwrap();
    assert_eq!(loaded.execution.unwrap().backend, DeviceBackend::Cpu as i32);
    let (failures, complete) = run_relations(
        &mut client,
        "unsealed-select",
        initial_graph(),
        vec![label("founded", "PERSON", "ORG")],
        0.0,
        true,
    )
    .await;
    assert!(failures.is_empty());
    assert_eq!(extract_rows(&complete.graph).1.len(), 2);
    server.stop().await;
}

/// `PRECISION_FASTEST` runs a sealed GLiREL package's DeBERTa-v2 encoder in
/// F16 on CUDA and Level Zero alone, as it does a GLiNER package's. An unsealed
/// package runs on the CPU encoder and refuses it before any device is chosen;
/// a sealed one refuses it on the CPU, naming the package kind.
#[tokio::test]
async fn glirel_packages_refuse_fastest_off_cuda_and_levelzero_and_without_encoder_bundle() {
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    for (name, pkg, says) in [
        ("unsealed-fastest", fixture::package(), "precision PRECISION_FASTEST: GLiREL packages without encoder-bundle"),
        (
            "sealed-fastest-cpu",
            fixture::package_with_core(),
            "(cpu): precision PRECISION_FASTEST: GLiREL packages run at PRECISION_FASTEST on cuda and levelzero alone",
        ),
    ] {
        let req = common::load_req(name, pkg.to_str().unwrap(), 1, turbo::TURBO_PRECISION_FASTEST);
        let err = client.load_bundle(req).await.unwrap_err();
        assert_eq!(common::refusal(&err), (Code::Unimplemented, TURBO_E_UNSUPPORTED_OPTION), "{err:?}");
        assert!(err.message().contains(says), "{name}: {err:?}");
    }
    server.stop().await;
}

#[tokio::test]
async fn glirel_package_cpu_and_cuda_parity_through_kserve() {
    let pkg = fixture::package_with_core();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let addr = format!("http://{}", server.local_addr());
    let mut client = AnalysisServiceClient::connect(addr.clone()).await.unwrap();
    let mut kserve = GrpcInferenceServiceClient::connect(addr).await.unwrap();

    let cpu_part = Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 });
    client
        .load_bundle(LoadBundleRequest {
            name: "glirel-cpu".into(),
            bundle: pkg.to_string_lossy().into_owned(),
            sessions: 2,
            device_name: cpu_part,
            ..Default::default()
        })
        .await
        .unwrap();

    let labels = || {
        vec![label("founded", "PERSON", "ORG"), label("located in", "ORG", "LOC"), label("works for", "PERSON", "ORG")]
    };
    let (failures, cpu_done) = run_relations(&mut client, "glirel-cpu", initial_graph(), labels(), 0.0, false).await;
    assert!(failures.is_empty(), "{failures:?}");
    let (_, cpu_rows) = extract_rows(&cpu_done.graph);
    assert_eq!(cpu_rows.len(), 10, "{cpu_rows:?}");

    let req_cuda = std::env::var("TURBO_TEST_REQUIRE_CUDA").is_ok_and(|v| !v.is_empty() && v != "0");
    if let Some((_, ord, cuda_name)) = device_available("cuda") {
        let cuda_part = Some(DeviceName { backend: DeviceBackend::Cuda as i32, ordinal: ord });
        for (name, dev, select) in [("glirel-cuda", cuda_part, false), ("glirel-select", None, true)] {
            let cap = client
                .load_bundle(LoadBundleRequest {
                    name: name.into(),
                    bundle: pkg.to_string_lossy().into_owned(),
                    sessions: 2,
                    device_name: dev,
                    select_device: select,
                    ..Default::default()
                })
                .await
                .unwrap()
                .into_inner()
                .capabilities
                .unwrap();
            let exec = cap.execution.unwrap();
            assert_eq!(exec.backend, DeviceBackend::Cuda as i32, "{name} must execute on CUDA");
            assert_eq!(exec.kind, DeviceKind::Gpu as i32);
            assert_eq!(exec.device_name, cuda_name);
            // The word BiLSTM and the heads run beside a CUDA encoder on that
            // GPU (turbo::device::glirel), as `recurrent_device()` and
            // `heads_device()` report them.
            assert_eq!(exec.parts, Some(ExecutionParts { encoder: cuda_part, recurrent: cuda_part, heads: cuda_part }));

            let meta = kserve
                .model_metadata(ModelMetadataRequest { name: name.into(), version: String::new() })
                .await
                .unwrap()
                .into_inner();
            assert_eq!(meta.properties.get("execution.parts.encoder").map(String::as_str), Some("cuda:0"));
            assert_eq!(meta.properties.get("execution.parts.recurrent").map(String::as_str), Some("cuda:0"));
            assert_eq!(meta.properties.get("execution.parts.heads").map(String::as_str), Some("cuda:0"));

            let (failures, gpu_done) = run_relations(&mut client, name, initial_graph(), labels(), 0.0, false).await;
            assert!(failures.is_empty(), "{failures:?}");
            let (_, gpu_rows) = extract_rows(&gpu_done.graph);
            assert_eq!(gpu_rows.len(), cpu_rows.len(), "{name}");
            let mut max_diff = 0.0f32;
            for (c, g) in cpu_rows.iter().zip(&gpu_rows) {
                assert_eq!((c.0, c.1, &c.2), (g.0, g.1, &g.2), "{name} endpoints/label mismatch");
                let diff = (c.3 - g.3).abs();
                max_diff = max_diff.max(diff);
                assert!(diff <= 1e-4, "{name} score {} vs cpu {} (diff {diff})", g.3, c.3);
            }
            eprintln!(
                "GLiREL fixture parity {name} on {cuda_name}: {} relations, max_abs_diff={max_diff:.3e}",
                gpu_rows.len()
            );
        }
    } else if req_cuda {
        panic!("TURBO_TEST_REQUIRE_CUDA set but no CUDA device listed ({})", version());
    }

    server.stop().await;
}

#[tokio::test]
async fn seeded_glirel_relations_preserve_multibyte_offsets_through_the_real_server() {
    let pkg = fixture::package_with_core();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    client
        .load_bundle(LoadBundleRequest {
            name: "glirel-mb".into(),
            bundle: pkg.to_string_lossy().into_owned(),
            sessions: 1,
            device_name: Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 }),
            ..Default::default()
        })
        .await
        .unwrap();

    // Multibyte prefix with both a 2-byte UTF-8 letter ('é') and a 4-byte
    // astral emoji ('😀', 2 UTF-16 code units) before the English sentences.
    let prefix = "Café 😀: ";
    let shift = prefix.len() as u32;
    let utf16_shift = prefix.encode_utf16().count() as u32;
    let text = format!("{prefix}{TEXT}");
    let prefix_tokens: Vec<(u32, u32)> = ["Café", "😀", ":"]
        .into_iter()
        .map(|w| {
            let start = prefix.find(w).unwrap() as u32;
            (start, start + w.len() as u32)
        })
        .collect();
    let tok_shift = prefix_tokens.len() as u32;
    let ascii_tokens =
        [(0, 4), (5, 12), (13, 18), (19, 21), (22, 31), (31, 32), (33, 37), (38, 43), (44, 47), (48, 53), (53, 54)];
    let mut tokens = prefix_tokens;
    tokens.extend(ascii_tokens.into_iter().map(|(s, e)| (s + shift, e + shift)));
    let mentions = [
        (shift, shift + 4, tok_shift, tok_shift + 1, "PERSON"),
        (shift + 13, shift + 18, tok_shift + 2, tok_shift + 3, "ORG"),
        (shift + 22, shift + 31, tok_shift + 4, tok_shift + 5, "LOC"),
        (shift + 33, shift + 37, tok_shift + 6, tok_shift + 7, "PERSON"),
        (shift + 48, shift + 53, tok_shift + 9, tok_shift + 10, "ORG"),
    ];
    let mb_graph = graph(&text, &[(0, shift + 32), (shift + 33, text.len() as u32)], &tokens, &mentions);

    let labels =
        vec![label("founded", "PERSON", "ORG"), label("located in", "ORG", "LOC"), label("works for", "PERSON", "ORG")];
    let (failures, complete) = run_relations(&mut client, "glirel-mb", mb_graph, labels, 0.0, true).await;
    assert!(failures.is_empty(), "{failures:?}");
    let (doc, rows) = extract_rows(&complete.graph);
    assert_eq!(rows.len(), 5, "{rows:?}");
    for (s, o, kind) in
        [(0, 1, "founded"), (0, 1, "works for"), (1, 2, "located in"), (3, 4, "founded"), (3, 4, "works for")]
    {
        assert!(rows.iter().any(|r| (r.0, r.1, r.2.as_str()) == (s, o, kind)), "{rows:?}");
    }

    let entities = doc.get::<Entities>().unwrap();
    let entity_slices: Vec<(u32, u32, &str)> =
        entities.spans.iter().map(|(_, s)| (s.start, s.end, &text[s.start as usize..s.end as usize])).collect();
    assert_eq!(
        entity_slices,
        [
            (shift, shift + 4, "Jobs"),
            (shift + 13, shift + 18, "Apple"),
            (shift + 22, shift + 31, "Cupertino"),
            (shift + 33, shift + 37, "Cook"),
            (shift + 48, shift + 53, "Apple"),
        ]
    );
    let relations = doc.get::<Relations>().unwrap();
    for (ix, rel_span) in relations.spans.iter() {
        let subj = entities.spans.get(relations.subject[ix.get()]);
        let obj = entities.spans.get(relations.object[ix.get()]);
        assert_eq!((rel_span.start, rel_span.end), (subj.start.min(obj.start), subj.end.max(obj.end)));
    }
    doc.get::<Evidence<Relations>>().unwrap().verify(&doc).unwrap();

    // Verify UTF-8 byte offsets and UTF-16 code-unit offsets on the served layer.
    let inspect_req = |mode: OffsetMode| InspectDocumentGraphRequest {
        graph: complete.graph.to_vec(),
        offsets: mode as i32,
        ..Default::default()
    };
    let utf8 = client.inspect_document_graph(inspect_req(OffsetMode::Utf8)).await.unwrap().into_inner();
    let utf16 = client.inspect_document_graph(inspect_req(OffsetMode::Utf16)).await.unwrap().into_inner();
    fn rel_layer(resp: &TypedDocumentResult) -> &TypedLayer {
        resp.layers.iter().find(|l| l.id == "turbo:relations").expect("turbo:relations layer")
    }
    let (l8, l16) = (rel_layer(&utf8), rel_layer(&utf16));
    assert_eq!(l8.annotations.len(), 5);
    assert_eq!(l16.annotations.len(), 5);
    for (a8, a16) in l8.annotations.iter().zip(&l16.annotations) {
        let s8 = &a8.spans[0];
        let s16 = &a16.spans[0];
        assert_eq!(s8.start - shift, s16.start - utf16_shift);
        assert_eq!(s8.end - shift, s16.end - utf16_shift);
    }

    server.stop().await;
}
