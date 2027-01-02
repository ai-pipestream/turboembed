//! End-to-end integration tests for `TurboSearchService` (issue `#1221`).

#![cfg(feature = "full")]

use crate::common;

use std::collections::HashMap;
use std::time::Duration;
use turbo_scratch::Scratch;

use tokio_stream::StreamExt;
use tonic::Code;
use tonic::transport::Channel;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::search::query_node::Clause;
use turbo_kserve::proto::search::turbo_search_service_client::TurboSearchServiceClient;
use turbo_kserve::proto::search::*;
use turbo_kserve::{Serve, Server};

fn default_models() -> Vec<ModelConfig> {
    vec![ModelConfig {
        bundle: common::tiny().to_str().unwrap().into(),
        name: None,
        device: Device::Select,
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }]
}

fn test_space(dim: u32) -> SpaceSpec {
    SpaceSpec {
        model: Some(ModelIdentity {
            id: "turbo/test-axis-16".into(),
            revision: "v1".into(),
            sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        }),
        dim,
        normalization: NormalizationMode::None as i32,
    }
}

fn vec16(axis: usize) -> Vec<f32> {
    let mut v = vec![0.1f32; 16];
    v[axis % 16] = 1.0;
    v
}

#[tokio::test]
async fn turbo_search_service_end_to_end() {
    let snap_dir = Scratch::at(std::env::temp_dir().join(format!("turbo-search-snaps-{}", std::process::id())));
    std::fs::create_dir_all(&snap_dir).unwrap();
    let srv =
        Server::start("127.0.0.1:0".parse().unwrap(), default_models(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .expect("start server");
    srv.set_search_snapshot_dir(&snap_dir);
    let addr = srv.local_addr();
    let channel = Channel::from_shared(format!("http://{addr}")).unwrap().connect().await.unwrap();
    let mut client = TurboSearchServiceClient::new(channel);

    let providers = client.list_search_providers(ListSearchProvidersRequest {}).await.unwrap().into_inner().providers;
    assert!(providers.iter().any(|p| p.id == "turbo-chunker:bm25-posting"));
    assert!(providers.iter().any(|p| p.id == "turbo-vector-index:turboquant"));
    assert!(providers.iter().any(|p| p.id == "turbo-vector-index:token-maxsim"));
    assert!(client.list_indexes(ListIndexesRequest {}).await.unwrap().into_inner().indexes.is_empty());
    assert!(client.list_aliases(ListAliasesRequest {}).await.unwrap().into_inner().aliases.is_empty());
    assert!(client.list_collections(ListCollectionsRequest {}).await.unwrap().into_inner().collections.is_empty());

    let col = client
        .set_collection(SetCollectionRequest {
            collection_name: "finance-corpus".into(),
            baseline_terms: vec!["neural".into(), "retrieval".into(), "pipeline".into()],
            oov_alert_threshold: 0.10,
        })
        .await
        .unwrap()
        .into_inner()
        .collection
        .unwrap();
    assert_eq!(col.collection_name, "finance-corpus");

    let mut watch_stream = client
        .watch_collection(WatchCollectionRequest { collection_name: "finance-corpus".into(), min_oov_ratio: 0.10 })
        .await
        .unwrap()
        .into_inner();
    let mut strict_watch = client
        .watch_collection(WatchCollectionRequest { collection_name: "finance-corpus".into(), min_oov_ratio: 0.99 })
        .await
        .unwrap()
        .into_inner();

    for (name, storage, bits, cal) in
        [("idx-flat", VectorStorageKind::FlatF32, 0, false), ("idx-quant", VectorStorageKind::TurboQuant, 4, true)]
    {
        client
            .create_index(CreateIndexRequest {
                spec: Some(IndexSpec {
                    index_name: name.into(),
                    space: Some(test_space(16)),
                    metric: DistanceMetric::Cosine as i32,
                    storage: storage as i32,
                    quant_bits: bits,
                    quant_calibrate: cal,
                    collection_name: "finance-corpus".into(),
                    embed_bundle: String::new(),
                    chunk_budget_tokens: 32,
                }),
                load_from_path: String::new(),
            })
            .await
            .unwrap();
    }

    client.set_alias(SetAliasRequest { alias: "active".into(), index_name: "idx-flat".into() }).await.unwrap();

    let doc1_text = "Neural retrieval pipeline in Paris for $1200. Hybrid search combines BM25 and SPLADE.";
    let doc2_text = "Neural sparse retrieval pipeline in Berlin. TurboQuant compresses dense vectors.";

    let make_docs = |target: &str| {
        vec![
            IndexDocumentRequest {
                index_name: target.into(),
                doc_id: "doc-1".into(),
                text: doc1_text.into(),
                graph: Vec::new(),
                chunks: vec![
                    ChunkInput {
                        chunk_id: "doc-1#0".into(),
                        level_kind: "sentence".into(),
                        span_start: 0,
                        span_end: 45,
                        parent_start: 0,
                        parent_end: doc1_text.len() as u32,
                        has_parent: true,
                        dense_vector: vec16(0),
                        sparse_terms: vec![SparseEntryProto {
                            term_id: 101,
                            term_text: "paris".into(),
                            weight: 2.5,
                            span_start: 29,
                            span_end: 34,
                            has_span: true,
                        }],
                        token_vectors: vec![
                            TokenVectorInput { values: vec16(0), span_start: 0, span_end: 6, has_span: true },
                            TokenVectorInput { values: vec16(1), span_start: 29, span_end: 34, has_span: true },
                        ],
                        attributes: HashMap::from([("region".into(), "eu".into())]),
                        ..Default::default()
                    },
                    ChunkInput {
                        chunk_id: "doc-1#1".into(),
                        level_kind: "sentence".into(),
                        span_start: 46,
                        span_end: doc1_text.len() as u32,
                        parent_start: 0,
                        parent_end: doc1_text.len() as u32,
                        has_parent: true,
                        dense_vector: vec16(2),
                        sparse_terms: vec![SparseEntryProto {
                            term_id: 202,
                            term_text: "splade".into(),
                            weight: 3.0,
                            span_start: 78,
                            span_end: 84,
                            has_span: true,
                        }],
                        token_vectors: vec![TokenVectorInput {
                            values: vec16(2),
                            span_start: 78,
                            span_end: 84,
                            has_span: true,
                        }],
                        attributes: HashMap::from([("region".into(), "eu".into())]),
                        ..Default::default()
                    },
                ],
                attributes: HashMap::new(),
                layout_boxes: vec![
                    LayoutBoxInput {
                        span: Some(SpanProto { start: 0, end: 45 }),
                        page: 1,
                        x0: 10.0,
                        y0: 20.0,
                        x1: 200.0,
                        y1: 40.0,
                    },
                    LayoutBoxInput {
                        span: Some(SpanProto { start: 46, end: doc1_text.len() as u32 }),
                        page: 2,
                        x0: 10.0,
                        y0: 50.0,
                        x1: 220.0,
                        y1: 80.0,
                    },
                ],
            },
            IndexDocumentRequest {
                index_name: target.into(),
                doc_id: "doc-2".into(),
                text: doc2_text.into(),
                graph: Vec::new(),
                chunks: vec![ChunkInput {
                    chunk_id: "doc-2#0".into(),
                    level_kind: "sentence".into(),
                    span_start: 0,
                    span_end: 43,
                    parent_start: 0,
                    parent_end: doc2_text.len() as u32,
                    has_parent: true,
                    dense_vector: vec16(3),
                    sparse_terms: vec![SparseEntryProto {
                        term_id: 303,
                        term_text: "berlin".into(),
                        weight: 2.0,
                        span_start: 36,
                        span_end: 42,
                        has_span: true,
                    }],
                    token_vectors: vec![TokenVectorInput {
                        values: vec16(3),
                        span_start: 36,
                        span_end: 42,
                        has_span: true,
                    }],
                    attributes: HashMap::from([("region".into(), "de".into())]),
                    ..Default::default()
                }],
                attributes: HashMap::new(),
                layout_boxes: vec![LayoutBoxInput {
                    span: Some(SpanProto { start: 0, end: 43 }),
                    page: 3,
                    x0: 15.0,
                    y0: 25.0,
                    x1: 180.0,
                    y1: 45.0,
                }],
            },
        ]
    };

    let idx_res = client.index_documents(tokio_stream::iter(make_docs("active"))).await.unwrap().into_inner();
    assert_eq!(idx_res.index_name, "idx-flat");
    assert_eq!(idx_res.indexed_documents, 2);
    assert_eq!(idx_res.indexed_chunks, 3);
    client.index_documents(tokio_stream::iter(make_docs("idx-quant"))).await.unwrap();

    let ev = tokio::time::timeout(Duration::from_secs(2), watch_stream.next()).await.unwrap().unwrap().unwrap();
    assert_eq!(ev.collection_name, "finance-corpus");
    assert!(ev.report.unwrap().oov_ratio > 0.10);
    assert!(tokio::time::timeout(Duration::from_millis(80), strict_watch.next()).await.is_err());

    // Natural-language query with extracted filter ($1200) narrows results to doc-1#0 only
    let nl_res = client
        .search(SearchRequest {
            index_name: "active".into(),
            natural_query: "neural retrieval in Paris for $1200".into(),
            query_ast: None,
            query_vector: vec16(0),
            query_space: Some(test_space(16)),
            top_k: 5,
            parent_expansion: Some(ParentExpansionSpec { enabled: true, max_parent_tokens: 100 }),
            rerank_bundle: String::new(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(nl_res.hits.len(), 1);
    assert_eq!(nl_res.hits[0].chunk_id, "doc-1#0");
    assert_eq!(nl_res.hits[0].parent_text, doc1_text);
    assert!(nl_res.hits[0].has_page_span);
    assert_eq!((nl_res.hits[0].page_start, nl_res.hits[0].page_end), (1, 1));
    assert_eq!(
        nl_res.hits[0].page_boxes,
        vec![PageBoundingBoxProto { page: 1, x0: 10.0, y0: 20.0, x1: 200.0, y1: 40.0 }]
    );
    assert!(!nl_res.document_heat.is_empty());

    assert!(nl_res.hits[0].attribution.as_ref().unwrap().join_contributions.is_empty());

    // One BM25 score can have multiple matched spans. It contributes once.
    let joined = client
        .search(SearchRequest {
            index_name: "active".into(),
            query_ast: Some(QueryNode {
                clause: Some(Clause::Join(JoinClause {
                    children: vec![
                        QueryNode {
                            clause: Some(Clause::Term(TermClause {
                                terms: vec!["neural".into(), "retrieval".into()],
                                ..Default::default()
                            })),
                        },
                        QueryNode {
                            clause: Some(Clause::Phrase(PhraseClause {
                                terms: vec!["neural".into(), "retrieval".into()],
                                ..Default::default()
                            })),
                        },
                    ],
                    ..Default::default()
                })),
            }),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(joined.hits.len(), 2);
    for hit in joined.hits {
        let a = hit.attribution.unwrap();
        let parts = &a.join_contributions;
        assert_eq!(parts.contains_key(&1), hit.doc_id == "doc-1");
        assert_eq!(a.signal_scores["bm25_term"], 2.0 * parts[&0] as f32);
        assert_eq!(parts.values().sum::<f64>() as f32, hit.score);
    }

    // Phrase query with slop = 0 vs slop = 1
    for (slop, want_hits) in [(0, 1), (1, 2)] {
        let pr = client
            .search(SearchRequest {
                index_name: "active".into(),
                natural_query: String::new(),
                query_ast: Some(QueryNode {
                    clause: Some(Clause::Phrase(PhraseClause {
                        terms: vec!["neural".into(), "retrieval".into()],
                        slop,
                        top_k: 5,
                    })),
                }),
                query_vector: Vec::new(),
                query_space: None,
                top_k: 5,
                parent_expansion: None,
                rerank_bundle: String::new(),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(pr.hits.len(), want_hits);
    }

    // Compound QueryNode AST (RRF over TurboQuant + Sparse + LateInteraction + Boost + Filter)
    let mut q_toks = vec16(0);
    q_toks.extend(vec16(1));
    let compound_res = client
        .search(SearchRequest {
            index_name: "idx-quant".into(),
            natural_query: String::new(),
            query_ast: Some(QueryNode {
                clause: Some(Clause::Join(JoinClause {
                    op: JoinOperator::And as i32,
                    fusion: FusionStrategy::ReciprocalRank as i32,
                    rrf_k: 60.0,
                    children: vec![
                        QueryNode {
                            clause: Some(Clause::Semantic(SemanticClause {
                                query_vector: vec16(0),
                                query_space: Some(test_space(16)),
                                query_text: String::new(),
                                top_k: 5,
                            })),
                        },
                        QueryNode {
                            clause: Some(Clause::Sparse(SparseClause {
                                query_terms: vec![SparseEntryProto {
                                    term_id: 101,
                                    term_text: "paris".into(),
                                    weight: 1.5,
                                    span_start: 0,
                                    span_end: 0,
                                    has_span: false,
                                }],
                                top_k: 5,
                            })),
                        },
                        QueryNode {
                            clause: Some(Clause::Boost(Box::new(BoostClause {
                                boost: 2.0,
                                child: Some(Box::new(QueryNode {
                                    clause: Some(Clause::LateInteraction(LateInteractionClause {
                                        query_token_vectors: q_toks,
                                        query_space: Some(test_space(16)),
                                        top_k: 5,
                                    })),
                                })),
                            }))),
                        },
                        QueryNode {
                            clause: Some(Clause::Filter(FilterClause {
                                doc_id: "doc-1".into(),
                                level_kind: "sentence".into(),
                                attributes: HashMap::from([("region".into(), "eu".into())]),
                                contains_text: "Paris".into(),
                            })),
                        },
                    ],
                })),
            }),
            query_vector: Vec::new(),
            query_space: None,
            top_k: 5,
            parent_expansion: None,
            rerank_bundle: String::new(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(compound_res.hits.len(), 1);
    let hit = &compound_res.hits[0];
    let parts = &hit.attribution.as_ref().unwrap().join_contributions;
    assert_eq!(parts.len(), 4);
    assert!(parts.values().all(|&p| p > 0.0 && p <= 1.0 / 61.0));
    assert_eq!(parts.values().sum::<f64>() as f32, hit.score);
    let sources: Vec<&str> =
        compound_res.hits[0].attribution.as_ref().unwrap().matched_spans.iter().map(|s| s.source.as_str()).collect();
    for want in ["turboquant", "sparse", "maxsim", "filter"] {
        assert!(sources.contains(&want), "missing attribution source {want}");
    }

    // PersistIndex + reload via CreateIndex(load_from_path) + SealIndex + Reindex with alias swap
    let persisted = client
        .persist_index(PersistIndexRequest { index_name: "idx-quant".into(), path: "quant.snap".into() })
        .await
        .unwrap()
        .into_inner();
    assert!(persisted.bytes_written > 0);

    let reloaded = client
        .create_index(CreateIndexRequest {
            spec: Some(IndexSpec { index_name: "idx-quant-reloaded".into(), ..Default::default() }),
            load_from_path: "quant.snap".into(),
        })
        .await
        .unwrap()
        .into_inner()
        .summary
        .unwrap();
    assert_eq!(reloaded.chunk_count, 3);

    let dup_reload = client
        .create_index(CreateIndexRequest {
            spec: Some(IndexSpec { index_name: "idx-quant-reloaded".into(), ..Default::default() }),
            load_from_path: "quant.snap".into(),
        })
        .await
        .unwrap_err();
    assert_eq!(dup_reload.code(), Code::AlreadyExists);

    let sealed = client.seal_index(SealIndexRequest { index_name: "idx-flat".into() }).await.unwrap().into_inner();
    assert!(sealed.summary.unwrap().sealed);
    assert_eq!(
        client.index_documents(tokio_stream::iter(make_docs("idx-flat"))).await.unwrap_err().code(),
        Code::FailedPrecondition
    );

    let reindexed = client
        .reindex(ReindexRequest {
            source_index: "idx-flat".into(),
            target_spec: Some(IndexSpec {
                index_name: "idx-v2".into(),
                space: Some(test_space(16)),
                metric: DistanceMetric::Cosine as i32,
                storage: VectorStorageKind::TurboQuant as i32,
                quant_bits: 4,
                quant_calibrate: false,
                collection_name: "finance-corpus".into(),
                embed_bundle: String::new(),
                chunk_budget_tokens: 32,
            }),
            swap_alias: "active".into(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(reindexed.swapped_alias, "active");
    assert_eq!(reindexed.summary.unwrap().chunk_count, 3);

    let listed_ix = client.list_indexes(ListIndexesRequest {}).await.unwrap().into_inner().indexes;
    let ix_names: Vec<&str> = listed_ix.iter().map(|s| s.index_name.as_str()).collect();
    assert_eq!(ix_names, vec!["idx-flat", "idx-quant", "idx-quant-reloaded", "idx-v2"]);
    assert!(listed_ix[0].sealed);
    assert_eq!(listed_ix[0].chunk_count, 3);

    let listed_aliases = client.list_aliases(ListAliasesRequest {}).await.unwrap().into_inner().aliases;
    assert_eq!(listed_aliases, vec![AliasEntry { alias: "active".into(), index_name: "idx-v2".into() }]);

    let listed_cols = client.list_collections(ListCollectionsRequest {}).await.unwrap().into_inner().collections;
    assert_eq!(listed_cols.len(), 1);
    assert_eq!(listed_cols[0].collection_name, "finance-corpus");
    assert_eq!(listed_cols[0].total_units, 6);

    client.delete_collection(DeleteCollectionRequest { collection_name: "finance-corpus".into() }).await.unwrap();
    assert!(client.list_collections(ListCollectionsRequest {}).await.unwrap().into_inner().collections.is_empty());
    assert_eq!(
        client
            .delete_collection(DeleteCollectionRequest { collection_name: "finance-corpus".into() })
            .await
            .unwrap_err()
            .code(),
        Code::NotFound
    );

    drop(watch_stream);
    drop(strict_watch);
    drop(client);
    srv.stop().await;
    let _ = std::fs::remove_dir_all(&snap_dir);
}

#[tokio::test]
async fn create_index_validates_quant_bits_before_u8_narrowing() {
    let srv = Server::start("127.0.0.1:0".parse().unwrap(), default_models(), MAX, Serve::default()).await.unwrap();
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    let req = |index_name: String, quant_bits: u32| CreateIndexRequest {
        spec: Some(IndexSpec {
            index_name,
            space: Some(test_space(16)),
            metric: DistanceMetric::Cosine as i32,
            storage: VectorStorageKind::TurboQuant as i32,
            quant_bits,
            ..Default::default()
        }),
        load_from_path: String::new(),
    };

    for (bits, want_bits) in [(0u32, 4u32), (2, 2), (3, 3), (4, 4)] {
        let res = client.create_index(req(format!("valid-bits-{bits}"), bits)).await.unwrap().into_inner();
        assert_eq!(res.summary.unwrap().quant_bits, want_bits, "quant_bits={bits}");
    }

    for bad_bits in [1u32, 5, 8, 256, 258, 259, 260, 65_538] {
        let err = client.create_index(req(format!("bad-bits-{bad_bits}"), bad_bits)).await.unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument, "expected InvalidArgument for quant_bits={bad_bits}");
    }

    srv.stop().await;
}
