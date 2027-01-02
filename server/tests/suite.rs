//! The server's tests, in one program. Each file here is a module of it,
//! so the server is linked once for all of them. `--test suite stream::` runs
//! the tests of `stream.rs`.
//!
//! A test that measures its whole process, or that a CI job or a script builds
//! by itself, is a program of its own, listed in `Cargo.toml` with the reason.

// Helpers that more than one file uses.
#[allow(dead_code)]
#[path = "pii_release/certs.rs"]
mod certs;
mod common;
#[cfg(feature = "full")]
#[path = "gliner2_progressive/fixture.rs"]
mod gliner2_progressive_fixture;
#[cfg(feature = "full")]
mod gliner_compiled;
#[cfg(feature = "full")]
#[path = "gliner_progressive/fixture.rs"]
mod gliner_progressive_fixture;
#[cfg(feature = "full")]
#[path = "glirel_progressive/fixture.rs"]
mod glirel_progressive_fixture;
#[cfg(feature = "full")]
#[path = "glirel_progressive/support.rs"]
mod glirel_progressive_support;
#[cfg(feature = "full")]
#[path = "inspect_safety/common.rs"]
mod inspect_safety_common;
mod kserve;
#[cfg(feature = "full")]
mod model_by_id_support;
#[cfg(feature = "full")]
#[path = "pii_policy/common.rs"]
mod pii_policy_common;
#[cfg(feature = "full")]
#[path = "pii_redact/fixture.rs"]
mod pii_redact_fixture;
#[cfg(feature = "full")]
#[path = "pii_release/fixture.rs"]
mod pii_release_fixture;
#[cfg(feature = "full")]
#[path = "progressive_heads/bundle.rs"]
mod progressive_heads_bundle;
#[cfg(feature = "full")]
#[path = "progressive_heads/harness.rs"]
mod progressive_heads_harness;
#[cfg(feature = "full")]
#[path = "search_quality/fixture.rs"]
mod search_quality_fixture;
#[cfg(feature = "full")]
#[path = "training_stream/fixture.rs"]
mod training_stream_fixture;
#[cfg(feature = "full")]
#[path = "typed_document/fixture.rs"]
mod typed_document_fixture;
#[cfg(feature = "full")]
#[path = "typed_envelope/fixtures.rs"]
mod typed_envelope_fixtures;
#[cfg(feature = "full")]
#[path = "typed_quotations/fixture.rs"]
mod typed_quotations_fixture;
#[cfg(feature = "full")]
mod vocab;

mod analyze_query_grpc;
mod auth_rpc_coverage;
mod bundle_reads;
mod case_fold_sentences;
mod catalog;
mod catalog_accept;
mod catalog_read;
mod catalog_s3_keys;
mod catalog_sources;
mod catalog_zoo;
mod concept_iri_served;
mod concepts_served;
mod config_file;
mod config_profiles;
mod config_reload;
mod deadline_budget;
mod default_pipeline_contract;
mod detected_devices;
mod device_named;
mod device_placement;
mod document_region;
mod doubtful_places;
mod execution_reporting;
mod fleet_security_priority_feedback;
mod full_text_graph;
mod full_text_graph_served;
mod gliner2_progressive;
mod gliner_core_bundle;
mod gliner_device;
mod gliner_hailo_served;
mod gliner_limit_served;
mod gliner_metadata_placement;
mod gliner_npu_served;
mod gliner_progressive;
mod gliner_readiness;
mod gliner_real_served;
mod glirel_licence;
mod glirel_served;
mod http_probes_and_otel;
mod infer;
mod infer_quantized;
mod input_binding;
mod inspect_contract;
mod inspect_format;
mod inspect_heatmap_offsets;
mod inspect_heatmap_shared;
mod inspect_heatmap_views;
mod inspect_instances;
mod inspect_layer_filter;
mod inspect_pairwise_query;
mod inspect_plan_costs;
mod inspect_refusals;
mod inspect_stacks;
mod java_result_conformance;
mod json_edge;
mod kserve_lite;
mod licence_gate;
mod limits;
mod metrics_cardinality;
mod metrics_exposition;
mod metrics_outcomes;
mod model_by_id;
mod model_by_id_store;
mod model_by_id_zoo;
mod offsets;
mod onednn_link;
mod ontology_trainer_served;
mod package_warm_device;
mod pii_age_safe_harbor;
mod pii_date;
mod pii_dictionary;
mod pii_disclosure;
mod pii_disclosure_coverage;
mod pii_disclosure_graph_identity;
mod pii_disclosure_identity_rule;
mod pii_disclosure_identity_surfaces;
mod pii_disclosure_lineage;
mod pii_disclosure_matrix;
mod pii_disclosure_rewrite;
mod pii_disclosure_search_identity;
mod pii_disclosure_search_projection;
mod pii_disclosure_search_quality;
mod pii_disclosure_search_quality_served;
mod pii_disclosure_search_rows;
mod pii_disclosure_sparse;
mod pii_disclosure_stream_identity;
mod pii_disclosure_terms;
mod pii_disclosure_windows;
mod pii_encryption_keys;
mod pii_kind_ids;
mod pii_policy_digest;
mod pii_policy_nemotron;
mod pii_policy_refusals;
mod pii_policy_strategies;
mod pii_redact;
mod pii_redact_detect;
mod pii_redact_output;
mod pii_redact_overlap;
mod pii_release;
mod pii_reversible;
mod pii_risk;
mod pii_zip_safe_harbor;
mod pipestream_progressive;
mod priority_queue_and_health_auth;
mod probe;
mod processing_receipt;
mod processing_receipt_config;
mod processing_receipt_stream;
mod processing_receipt_validate;
mod progressive;
mod progressive_cache;
mod progressive_case_fold_names;
mod progressive_chunk_size_weight;
mod progressive_clause_cuts;
mod progressive_heads;
mod progressive_heads_all;
mod progressive_heads_conllu;
mod progressive_heads_device;
mod progressive_heads_punct;
mod progressive_heads_sentence_input;
mod progressive_heads_word_readers;
mod progressive_heads_words;
mod progressive_heads_xpos;
mod progressive_heads_xpos_words;
mod progressive_profiles;
mod progressive_query_steps;
mod progressive_refused_store;
mod progressive_rule_entities;
mod progressive_rule_sentences;
mod progressive_seed;
mod progressive_snapshots;
mod progressive_typed_result;
mod progressive_unused_model;
mod proto_v1;
mod python_client;
mod qa_device;
mod records;
mod reflection;
mod reflection_imports;
mod relation_limit_served;
mod request_batching;
mod rerank_highlight_grpc;
mod rerank_qa;
mod result_identity_readers;
mod results;
mod results_rerank;
mod runtime_log;
mod search_bundles;
mod search_projection_presence;
mod search_projection_sink;
mod search_quality_language_and_spans;
mod search_quality_measure_edges;
mod search_quality_views;
mod search_quality_views_validate;
mod search_service;
mod search_session_pool;
mod server;
mod sink;
mod sink_losses;
mod sink_redact;
mod sink_typed;
mod sparse_device;
mod speed;
mod startup;
mod static_empty_rows;
mod stop;
mod stream;
mod stream_bounds;
mod stream_ceiling;
mod stream_ended_reader;
mod stream_input_errors;
mod stream_multires_vectors;
mod stream_non_finite;
mod stream_quantized;
mod stream_sparse_tokens;
mod stream_sparse_tokens_bounds;
mod stream_speed;
mod stream_truncation;
mod stream_vector_codes;
mod temporal_sign_context;
mod tls_metrics_deadline;
mod training;
mod training_component;
mod training_stream;
mod training_stream_commit;
mod training_stream_component;
mod truncate_limit;
mod typed_asset_projection;
mod typed_category_evidence;
mod typed_cross_instance_edges;
mod typed_document;
mod typed_document_regressions;
mod typed_envelope;
mod typed_envelope_identity;
mod typed_event_projection;
mod typed_event_regressions;
mod typed_index_edges;
mod typed_java_cases;
mod typed_key_value_regressions;
mod typed_nested_regressions;
mod typed_outcomes;
mod typed_pii_edits;
mod typed_pii_enclosing;
mod typed_pii_findings_only;
mod typed_pii_invariants;
mod typed_pii_reject_reasons;
mod typed_producer_provenance;
mod typed_projection_edges;
mod typed_projection_votes;
mod typed_provenance_presence;
mod typed_quality_regressions;
mod typed_quotations;
mod typed_quotations_fragments;
mod typed_quotations_validation;
mod typed_reference_edges;
mod typed_shared_regressions;
mod typed_token_graph;
mod typed_wire_unknown;
mod vocabulary_binding;
mod vocabulary_binding_hash;
mod vocabulary_import;
mod vocabulary_learn;
mod vocabulary_suggest;
mod workbench;
mod zoo_tls_env;
