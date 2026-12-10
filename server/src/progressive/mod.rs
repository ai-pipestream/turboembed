//! Progressive single-document pipeline analysis (`AnalyzeDocumentProgressive`,
//! issue `#1218`): compiles an [`Analyzer`] DAG from [`AnalyzePipelineRequest`],
//! executes ready steps in parallel via [`Analyzer::run_progressive`], and
//! streams [`AnalyzeProgressiveEvent`] messages with strictly increasing 1-based
//! sequence numbers as each branch completes.

pub(crate) mod cache;
mod config;
pub(crate) mod configured;
#[cfg(test)]
mod deadline_receipt_tests;
mod failure;
mod normalize;
pub mod profiles;
pub mod seed;
#[cfg(test)]
mod step_error_tests;
mod steps;
mod typed;

use std::collections::HashSet;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

use tokio::sync::mpsc;
use tokio_stream::Stream;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Analyzer, Document};

use crate::api::{Failure, TURBO_E_CAPACITY, TURBO_E_INTERNAL, TURBO_E_INVALID_ARGUMENT};
use crate::deadline::{Deadline, deadline_status};
use crate::kserve::Reply;
use crate::metrics::{DocGuard, Metrics, StreamGuard};
use crate::offsets::OffsetMode;
use crate::proto::result::analyze_progressive_event::Event;
use crate::proto::result::{
    AnalysisLayerBatch, AnalysisStarted, AnalysisStepFailure, AnalyzeFailure, AnalyzePipelineRequest,
    AnalyzeProgressiveEvent, DocumentGraphResponse, InputBinding, LayerErrorKind,
};
use crate::results::MAX_GRAPH_BYTES;
use crate::results::disclosure::{Disclosure, PiiOutputPolicy, holds_pii, plans_pii};
use crate::results::document::{codecs, export_document_response, layer_info, view_info};
use crate::results::receipt::error::of_error;
use crate::results::receipt::{self, Operation, check_operation_key};
use crate::results::typed::identity::{bound, check_binding, input_identity_with, result_identity_with};
use crate::sink::SinkForwarder;
use crate::state::State;
use crate::status::to_status;
use crate::stream::guard::reply_on_panic;

use crate::pii_policy;
pub use profiles::{
    ANNOTATE_V1, AnalysisProfile, DEFAULT_V1, MINIMAL_V1, PROFILES, RETRIEVAL_V1, find_profile, profile_capabilities,
};
pub(crate) use steps::{
    CHUNKING_STEPS, DEFAULT_STEPS, MINIMAL_STEPS, StepOptions, compile_analyzer_with_state, compile_pipeline,
    served_encoder_options, takes_policy,
};
pub use steps::{
    Models, PLACES, compile_analyzer, compile_analyzer_with_models, compile_analyzer_with_redaction, heads,
};

/// Server-streaming response type for `AnalyzeDocumentProgressive`, carrying a
/// drop guard that sets the cooperative cancellation flag as soon as the stream
/// is dropped by the client or tonic transport.
pub struct ProgressiveStream {
    inner: ReceiverStream<std::result::Result<AnalyzeProgressiveEvent, Status>>,
    cancel: Arc<AtomicBool>,
    _stream_guard: Option<StreamGuard>,
    _doc_guard: Option<DocGuard>,
}

impl Drop for ProgressiveStream {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Stream for ProgressiveStream {
    type Item = std::result::Result<AnalyzeProgressiveEvent, Status>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

fn plain(f: Failure) -> Status {
    to_status(&f, &[])
}

fn bad(msg: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, 0, msg)
}

/// Validates `req`, builds the [`Analyzer`] DAG, and starts the progressive
/// execution task feeding the returned [`ProgressiveStream`]. With `sink`,
/// the complete graph the client was handed is then forwarded to it, after
/// the reply has ended: a full queue drops and counts it.
pub(crate) async fn start_progressive(
    state: &Arc<State>,
    req: Request<AnalyzePipelineRequest>,
    sink: Option<Arc<SinkForwarder>>,
    pii_policy: PiiOutputPolicy,
) -> Reply<ProgressiveStream> {
    let priority =
        crate::priority::Priority::from_metadata(req.metadata())?.unwrap_or(crate::priority::Priority::Interactive);
    let deadline = Deadline::from_request(&req)?;
    deadline.check()?;
    let cancel = Arc::clone(deadline.cancel_flag());
    let req = req.into_inner();
    let offsets = OffsetMode::from_proto(req.offsets).map_err(plain)?;
    check_operation_key(&req.operation_key).map_err(plain)?;
    check_binding(req.binding.as_ref(), "binding").map_err(plain)?;
    let disclosure = Disclosure::decide(req.pii_output.as_ref(), pii_policy).map_err(plain)?;

    let typed = req.typed_result.as_ref().map(typed::target).transpose().map_err(plain)?;
    let planning_state = Arc::clone(state);
    let scope = cache::CallScope::new(priority, Arc::clone(&cancel));
    let planning_deadline = deadline.clone();
    // A cold cache opens files under its registration's mutex. Await planning
    // before opening the stream so constructor errors remain RPC refusals.
    let (req, doc, analyzer) = tokio::task::spawn_blocking(move || {
        planning_deadline.check()?;
        let doc = build_initial_document(&req, offsets)?;
        build_pipeline(&planning_state, &req, &doc, scope).map(|analyzer| (req, doc, analyzer))
    })
    .await
    .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the progressive planning task failed: {e}"))))??;
    let mut op = Operation::start(&req.operation_key);
    op.requested_steps = analyzer.step_ids().into_iter().map(str::to_owned).collect();

    let task_cancel = Arc::clone(&cancel);
    let task_deadline = deadline.clone();
    let (tx, rx) = mpsc::channel::<std::result::Result<AnalyzeProgressiveEvent, Status>>(32);

    let doc_id = req.doc_id.clone();
    let proto_offsets = offsets.to_proto();
    let (stream_guard, doc_guard) = (Some(state.metrics.track_stream()), Some(state.metrics.track_docs(1, None)));

    let (sink_doc_id, binding, metrics) = (doc_id.clone(), req.binding.clone(), state.metrics.clone());
    tokio::task::spawn_blocking(move || {
        // The run owns the stream's senders, so the reply has ended when
        // it returns; a panic in it ends the reply INTERNAL (#2516).
        let answer = Answer { doc_id, offsets: proto_offsets, disclosure, binding: binding.clone(), typed, metrics };
        let reply = tx.clone();
        let run = move || run_progressive_task(answer, doc, analyzer, task_cancel, task_deadline, tx, op);
        let delivered = reply_on_panic(reply, "the progressive analysis task", run).flatten();
        if let (Some(sink), Some((exported, doc))) = (sink, delivered) {
            // A refusal is counted in the forwarder's stats.
            let _ = sink.offer_exported(&sink_doc_id, exported, &doc, binding.as_ref());
        }
    });

    Ok(Response::new(ProgressiveStream {
        inner: ReceiverStream::new(rx),
        cancel,
        _stream_guard: stream_guard,
        _doc_guard: doc_guard,
    }))
}

fn check_graph_cap(what: &str, len: usize) -> Result<(), Status> {
    if len as u64 > MAX_GRAPH_BYTES {
        let msg = format!("{what} length {len} exceeds max_graph_bytes ({MAX_GRAPH_BYTES})");
        return Err(plain(Failure::new(TURBO_E_CAPACITY, 0, msg)));
    }
    Ok(())
}

fn build_initial_document(req: &AnalyzePipelineRequest, offsets: OffsetMode) -> Result<Document, Status> {
    if let Some(seed) = &req.structure_seed {
        if !req.initial_graph.is_empty() || !req.source_bytes.is_empty() || !req.text.is_empty() {
            return Err(plain(bad(
                "structure_seed carries the text: leave text, source_bytes and initial_graph empty",
            )));
        }
        check_graph_cap("structure_seed text", seed.text.len())?;
        return seed::seed_document(seed, offsets).map_err(plain);
    }

    if !req.initial_graph.is_empty() {
        check_graph_cap("initial_graph", req.initial_graph.len())?;
        let graph = DocumentGraph::from_bytes(&req.initial_graph)
            .map_err(|e| plain(bad(format!("initial_graph decode: {e}"))))?;
        return import(&graph, codecs()).map_err(|e| plain(bad(format!("initial_graph import: {e}"))));
    }

    if !req.source_bytes.is_empty() {
        check_graph_cap("source_bytes", req.source_bytes.len())?;
        let text = std::str::from_utf8(&req.source_bytes)
            .map_err(|e| plain(bad(format!("source_bytes is not valid UTF-8: {e}"))))?;
        return Ok(Document::new(text));
    }

    check_graph_cap("text", req.text.len())?;
    Ok(Document::new(req.text.as_str()))
}
fn build_pipeline(
    state: &State,
    req: &AnalyzePipelineRequest,
    initial_doc: &Document,
    scope: cache::CallScope,
) -> Result<Analyzer, Status> {
    // An operator's profile from the config file (#3523), when the request
    // names one: its steps, requirements and the settings it fixes.
    let configured = match req.steps.is_empty() && find_profile(&req.profile).is_none() {
        true => state.profiles.find(&req.profile).map_err(plain)?,
        false => None,
    };
    let pinned = configured.as_deref().map(|p| configured::pin(state, p, req)).transpose().map_err(plain)?;
    let configured_required = configured.as_deref().map(|p| p.required_bundles()).unwrap_or_default();
    let (step_names, profile_name, required_bundles): (Vec<&str>, &str, &[&str]) = if !req.steps.is_empty() {
        (req.steps.iter().map(String::as_str).collect(), "", &[]) // The profile is overridden: a refusal names none.
    } else if let Some(p) = find_profile(req.profile.as_str()) {
        (p.steps.to_vec(), p.name, p.required_bundles)
    } else if let Some(p) = configured.as_deref() {
        (p.steps(), p.config.name.as_str(), &configured_required)
    } else {
        match req.profile.as_str() {
            "" | "default" | "standard" => (DEFAULT_STEPS.to_vec(), req.profile.as_str(), &[]),
            "minimal" => (MINIMAL_STEPS.to_vec(), req.profile.as_str(), &[]),
            "chunking" => (CHUNKING_STEPS.to_vec(), req.profile.as_str(), &[]),
            other => {
                let names = state.profiles.names();
                let configured = match names.is_empty() {
                    true => String::new(),
                    false => format!(", or a configured profile ('{}')", names.join("', '")),
                };
                return Err(plain(bad(format!(
                    "unknown pipeline profile '{other}': expected 'default-v1', 'retrieval-v1', 'minimal-v1', 'annotate-v1', 'default', 'minimal', or 'chunking'{configured}"
                ))));
            }
        }
    };

    let redaction = match (&req.pii_redaction, pinned.as_ref().and_then(|p| p.redaction.clone())) {
        (_, Some(fixed)) => Some(fixed),
        (None, None) => None,
        (Some(sel), None) => Some(
            pii_policy::select(sel, &state.pii_policies, &*state.pii_resolver)
                .map_err(|e| plain(bad(e.to_string())))?,
        ),
    };
    let (model, relation_model) = match &pinned {
        Some(p) => (p.model, p.relation_model),
        None => (req.model.as_str(), req.relation_model.as_str()),
    };
    let open_span = config::open_span(req.open_span.as_ref()).map_err(plain)?;
    compile_analyzer_with_state(
        initial_doc,
        &step_names,
        Some(state),
        model,
        profile_name,
        required_bundles,
        StepOptions {
            redaction: redaction.as_ref(),
            open_span,
            ensemble: req.open_span.as_ref().and_then(|s| s.ensemble.as_ref()),
            relations: config::relations(req.relations.as_ref()),
            relation_model,
            vocabulary: req.vocabulary.as_ref(),
            chunk_budget: req.chunk_budget.as_ref(),
            query: pinned.as_ref().and_then(|p| p.query.as_ref()).or(req.query.as_ref()),
            scope,
        },
    )
    .map_err(plain)
}

/// Sends the terminal receipt of `op` over `doc`: `result` is the
/// identity of the complete graph, absent when there is none, and
/// `binding` the caller's, copied as given. Without `digests`, when the
/// graph is withheld, the receipt names the input by its lengths alone
/// (#2403). Returns whether the client took it.
fn send_receipt(
    tx: &mpsc::Sender<std::result::Result<AnalyzeProgressiveEvent, Status>>,
    sequence: u64,
    (op, binding, digests): (&Operation, Option<&InputBinding>, bool),
    doc: &Document,
    result: Option<crate::proto::result::ResultIdentity>,
) -> bool {
    let receipt = receipt::build(op, doc, input_identity_with(doc, binding, digests), result, &[]);
    tx.blocking_send(Ok(AnalyzeProgressiveEvent { sequence, event: Some(Event::Receipt(receipt)) })).is_ok()
}

/// What the answer is about and how it is told: the client's document id
/// and offset unit, the PII disclosure its request asked for, and its
/// binding of the input.
struct Answer {
    doc_id: String,
    offsets: i32,
    disclosure: Disclosure,
    binding: Option<InputBinding>,
    typed: Option<typed::Target>,
    metrics: Arc<Metrics>,
}

fn run_progressive_task(
    answer: Answer,
    mut doc: Document,
    analyzer: Analyzer,
    cancel: Arc<AtomicBool>,
    deadline: Deadline,
    tx: mpsc::Sender<std::result::Result<AnalyzeProgressiveEvent, Status>>,
    mut op: Operation,
) -> Option<(DocumentGraphResponse, Document)> {
    let Answer { mut doc_id, offsets: proto_offsets, disclosure, binding, typed, metrics } = answer;
    // Whether snapshots may carry graph bytes is decided for the request
    // before anything streams: a pipeline that will write PII findings
    // withholds them from the first snapshot on, since the text is the
    // same before the PII step runs as after (#1904).
    let snapshot_graphs = disclosure.full_text || !(holds_pii(&doc) || plans_pii(&analyzer));
    // The terminal receipt follows the same decision: a pipeline that
    // plans PII findings names no digest of its input or result, even
    // when it is cancelled before the PII step wrote its layer (#2403).
    if deadline.is_expired() {
        let _ = tx.blocking_send(Err(deadline_status()));
        return None;
    }
    let mut seq = 1u64;
    let c = codecs();
    let initial_export = match export(&doc, c) {
        Ok(g) => g,
        Err(e) => {
            let _ = tx.blocking_send(Err(plain(Failure::new(
                TURBO_E_INTERNAL,
                0,
                format!("initial document export failed: {e}"),
            ))));
            return None;
        }
    };

    let started = AnalyzeProgressiveEvent {
        sequence: seq,
        event: Some(Event::Started(AnalysisStarted {
            // Kept only for a typed projection to name; moved otherwise.
            doc_id: if typed.is_some() { doc_id.clone() } else { std::mem::take(&mut doc_id) },
            offsets: proto_offsets,
            step_ids: analyzer.step_ids().into_iter().map(str::to_owned).collect(),
            views: initial_export.views.iter().map(|r| view_info(&initial_export, r)).collect(),
        })),
    };
    if tx.blocking_send(Ok(started)).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return None;
    }

    let (mut docs, mut tally) = (vec![doc], crate::metrics::StepTally::default());
    analyzer.run_progressive(&mut docs, &cancel, |ev| {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        seq += 1;
        op.executed_steps.push(ev.timing.step_id.to_owned());
        let current_doc = &ev.docs[0];
        let snap_graph = match export(current_doc, c) {
            Ok(g) => g,
            Err(e) => {
                let _ = tx.blocking_send(Err(plain(Failure::new(
                    TURBO_E_INTERNAL,
                    0,
                    format!("step '{}' export failed: {e}", ev.timing.step_id),
                ))));
                cancel.store(true, Ordering::Relaxed);
                return;
            }
        };

        let written_names: HashSet<(String, String)> =
            ev.timing.written.iter().map(|k| (k.layer.to_string(), k.name.to_owned())).collect();

        let wrote_skipped = ev
            .timing
            .written
            .iter()
            .any(|&k| matches!(current_doc.status(k), Some(turbo_analysis::Status::Skipped(_))));
        let msg = if let Some(err) = ev.failure {
            let affected_layers = snap_graph
                .layers
                .iter()
                .filter(|r| {
                    written_names.contains(&(r.layer.clone(), r.instance.clone()))
                        || matches!(r.status, turbo_analysis::export::StatusRecord::Skipped(_))
                })
                .map(|r| layer_info(&snap_graph, r))
                .collect();
            let error = of_error(&err);
            let kind = LayerErrorKind::try_from(error.kind).unwrap_or_default();
            AnalyzeProgressiveEvent {
                sequence: seq,
                event: Some(Event::StepFailed(AnalysisStepFailure {
                    step_id: ev.timing.step_id.to_owned(),
                    stage: ev.timing.stage as u32,
                    duration_us: ev.timing.duration_us,
                    failure: Some(AnalyzeFailure {
                        turbo_code: error.turbo_code,
                        field: 0,
                        message: failure::step_message(ev.timing.step_id, &err, kind),
                    }),
                    skipped_dependents: ev.skipped_dependents.into_iter().map(str::to_owned).collect(),
                    layers: affected_layers,
                    error: Some(error),
                })),
            }
        } else {
            let new_layers = snap_graph
                .layers
                .iter()
                .filter(|r| written_names.contains(&(r.layer.clone(), r.instance.clone())))
                .map(|r| layer_info(&snap_graph, r))
                .collect();
            let views = snap_graph.views.iter().map(|r| view_info(&snap_graph, r)).collect();
            let graph_bytes = if !snapshot_graphs {
                Vec::new()
            } else {
                match snap_graph.to_bytes() {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(plain(Failure::new(
                            TURBO_E_INTERNAL,
                            0,
                            format!("step '{}' encode failed: {e}", ev.timing.step_id),
                        ))));
                        cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            };
            if graph_bytes.len() as u64 > MAX_GRAPH_BYTES {
                let _ = tx.blocking_send(Err(plain(Failure::new(
                    TURBO_E_CAPACITY,
                    0,
                    format!(
                        "step '{}' graph snapshot length {} exceeds max_graph_bytes ({MAX_GRAPH_BYTES})",
                        ev.timing.step_id,
                        graph_bytes.len()
                    ),
                ))));
                cancel.store(true, Ordering::Relaxed);
                return;
            }
            AnalyzeProgressiveEvent {
                sequence: seq,
                event: Some(Event::LayersReady(AnalysisLayerBatch {
                    completed_step: ev.timing.step_id.to_owned(),
                    stage: ev.timing.stage as u32,
                    duration_us: ev.timing.duration_us,
                    layers: new_layers,
                    views,
                    graph: graph_bytes,
                })),
            }
        };

        tally.count(&metrics, &msg, wrote_skipped);
        if tx.blocking_send(Ok(msg)).is_err() {
            cancel.store(true, Ordering::Relaxed);
        }
    });

    doc = docs.pop().expect("single document");
    if deadline.is_expired() {
        // The deadline cancelled the run: what ran is on the receipt, and
        // no result was handed over.
        op.cancelled = true;
        let _ = send_receipt(&tx, seq + 1, (&op, binding.as_ref(), snapshot_graphs), &doc, None);
        let _ = tx.blocking_send(Err(deadline_status()));
        return None;
    }
    if cancel.load(Ordering::Relaxed) {
        return None;
    }

    // The sink is offered the whole export and applies its own disclosure
    // (docs/grpc-sink.md); the client is answered under the request's.
    let full = export_document_response(&doc, &Disclosure::FULL);
    let answered = if disclosure.graph(&doc) { full.clone() } else { export_document_response(&doc, &disclosure) };
    let projected = match (&full, typed) {
        (Ok(f), Some(t)) => typed::project(&doc_id, &f.graph, t, binding.as_ref(), &op.key, &disclosure).map(Some),
        // Unasked, or the export failed, which is the stream's answer.
        _ => Ok(None),
    };
    match full.and_then(|full| answered.and_then(|complete| projected.map(|t| (full, complete, t)))) {
        Ok((full, mut complete, projected)) => {
            // The client's findings projection carries the request's binding.
            complete.findings = complete.findings.map(|f| bound(f, binding.as_ref()));
            complete.typed = projected;
            seq += 1;
            // The result is the complete graph; a client that was not
            // handed its bytes is not handed their digest either (#2403).
            let digests = disclosure.graph(&doc);
            let result = result_identity_with(&full.graph, digests);
            // What the sink is offered: the bytes, layers and views of the
            // export, and the document they were exported from.
            let exported = DocumentGraphResponse {
                graph: full.graph,
                layers: full.layers,
                views: full.views,
                ..Default::default()
            };
            let event = AnalyzeProgressiveEvent { sequence: seq, event: Some(Event::Complete(complete)) };
            if tx.blocking_send(Ok(event)).is_err() {
                return None;
            }
            // The terminal receipt; a client that left before it holds an
            // incomplete stream, but it was handed the complete graph.
            let _ = send_receipt(&tx, seq + 1, (&op, binding.as_ref(), digests), &doc, Some(result));
            Some((exported, doc))
        }
        Err(f) => {
            let _ = tx.blocking_send(Err(plain(f)));
            None
        }
    }
}
