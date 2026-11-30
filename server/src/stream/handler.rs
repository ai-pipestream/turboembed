//! One AnalyzeStream call (issue #722): reads the header, refuses what
//! it cannot mean the way the capability listing advertises, and wires
//! the reader and the engine to the response stream. The response
//! channel is bounded by the window: a client that does not read stops
//! the engine, then the queue, then the reader, so memory stays under
//! the advertised caps all the way down.

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::{Stream, StreamExt};
use tonic::{Response, Status, Streaming};

use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_ENUM, TURBO_E_UNSUPPORTED_OPTION, names};
use crate::deadline::{Deadline, deadline_status};
use crate::kserve::Reply;
use crate::metrics::TrackedStream;
use crate::offsets::OffsetMode;
use crate::proto::result::analyze_stream_request::Kind;
use crate::proto::result::{AnalyzeOptions, AnalyzeOrder, AnalyzeOutput, AnalyzeStreamRequest, AnalyzeStreamResponse};
use crate::results::multires::MultiResRequestOptions;
use crate::sink::SinkForwarder;
use crate::state::State;
use crate::status::to_status;
use crate::stream::engine::{self, Config};
use crate::stream::input::InputFailed;
use crate::stream::reader::Reader;
use crate::stream::{
    DEFAULT_BATCH_LINGER, Dead, MAX_BATCH_LINGER, MAX_INFLIGHT_ITEMS_PER_STREAM, MAX_QUEUED_BYTES_PER_STREAM,
    MAX_QUEUED_ITEMS_PER_STREAM, Shared,
};
use turbo::TURBO_QUANTIZE_NONE;

/// The response stream of one AnalyzeStream call.
pub(crate) type AnswerStream = Pin<Box<dyn Stream<Item = std::result::Result<AnalyzeStreamResponse, Status>> + Send>>;

fn invalid(message: impl Into<String>) -> Status {
    to_status(&Failure::new(TURBO_E_INVALID_ARGUMENT, 0, message), &[])
}

fn bad_enum(name: &str, value: u32, table: &[(u32, &str)]) -> Failure {
    let all: Vec<&str> = table.iter().map(|(_, n)| *n).collect();
    Failure::new(TURBO_E_INVALID_ENUM, 0, format!("{name} {value}: not one of {}", all.join(", "),))
}

/// Validated per-document options, output kind, and wire offset mode.
#[derive(Clone, Debug)]
pub(crate) struct DocOptions {
    /// int8_ranges is NULL here; the batch's run points it at `int8_ranges`.
    pub(crate) embed: turbo::turbo_embed_options,
    pub(crate) int8_ranges: Option<Arc<[f32]>>,
    pub(crate) output: AnalyzeOutput,
    pub(crate) offsets: OffsetMode,
    pub(crate) sparse_top_k: u32,
    pub(crate) sparse_floor: f32,
    pub(crate) multires: MultiResRequestOptions,
    pub(crate) token_stride: u32,
}

/// Validates the output kind, offset mode, and options of one
/// `AnalyzeDocument`.
pub(crate) fn doc_options(output: i32, offsets: i32, o: Option<&AnalyzeOptions>) -> Result<DocOptions, Failure> {
    let output = AnalyzeOutput::try_from(output).map_err(|_| {
        Failure::new(
            TURBO_E_INVALID_ENUM,
            0,
            format!(
                "output {output}: not one of ANALYZE_OUTPUT_VECTORS, ANALYZE_OUTPUT_SPARSE_TERMS, ANALYZE_OUTPUT_TOKEN_VECTORS, ANALYZE_OUTPUT_VECTOR_CODES, ANALYZE_OUTPUT_DOCUMENT_GRAPH, ANALYZE_OUTPUT_MULTIRES_VECTORS"
            ),
        )
    })?;
    let offsets = OffsetMode::from_proto(offsets)?;
    let embed = options(o)?;
    let raw = o.cloned().unwrap_or_default();
    if !raw.sparse_floor.is_finite() || raw.sparse_floor < 0.0 {
        return Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            0,
            format!("sparse_floor {}: must be a finite number >= 0", raw.sparse_floor),
        ));
    }
    if raw.quantization > TURBO_QUANTIZE_NONE && !matches!(output, AnalyzeOutput::Vectors | AnalyzeOutput::VectorCodes)
    {
        return Err(Failure::new(
            TURBO_E_UNSUPPORTED_OPTION,
            7,
            format!("quantization {}: sparse terms and token vectors are f32 alone", raw.quantization),
        ));
    }
    if output == AnalyzeOutput::VectorCodes && raw.quantization <= TURBO_QUANTIZE_NONE {
        return Err(Failure::new(
            TURBO_E_UNSUPPORTED_OPTION,
            7,
            format!(
                "quantization {}: vector codes need TURBO_QUANTIZE_INT8 or TURBO_QUANTIZE_UBINARY",
                raw.quantization
            ),
        ));
    }
    let int8_ranges = (!raw.int8_ranges.is_empty()).then(|| Arc::from(raw.int8_ranges.as_slice()));
    let multires = MultiResRequestOptions::from_proto(
        output,
        &raw.matryoshka_dims,
        raw.emit_sentence_vectors,
        raw.emit_row_sha256,
        raw.turboquant_bits,
        raw.turboquant_calibrate,
    )?;
    Ok(DocOptions {
        embed,
        int8_ranges,
        output,
        offsets,
        sparse_top_k: raw.sparse_top_k,
        sparse_floor: raw.sparse_floor,
        multires,
        token_stride: raw.token_stride,
    })
}

/// The document's options as one turbo_embed_options, each field 0 or a
/// constant the header names, exactly what the single-document call's
/// parameters carry. An unknown value is the document's own refusal.
pub(crate) fn options(o: Option<&AnalyzeOptions>) -> Result<turbo::turbo_embed_options, Failure> {
    let o = o.cloned().unwrap_or_default();
    let pick = |name: &str, value: u32, table: &[(u32, &str)]| -> Result<u32, Failure> {
        if value == 0 || table.iter().any(|(v, _)| *v == value) { Ok(value) } else { Err(bad_enum(name, value, table)) }
    };
    Ok(turbo::turbo_embed_options {
        struct_size: size_of::<turbo::turbo_embed_options>() as u32,
        truncate: pick("truncate", o.truncate, names::TRUNCATE)?,
        max_tokens: o.max_tokens,
        prompt_role: pick("prompt_role", o.prompt_role, names::PROMPT)?,
        normalize: pick("normalize", o.normalize, names::NORMALIZE)?,
        pooling: pick("pooling", o.pooling, names::POOLING)?,
        output_dim: o.output_dim,
        quantization: pick("quantization", o.quantization, names::QUANTIZE)?,
        int8_ranges: std::ptr::null(),
        layers: 0,
        layer_alone: 0,
    })
}

/// The header's order and flow-control knobs, capped by what
/// ServerLimits.stream advertises.
fn config(header: crate::proto::result::AnalyzeStreamHeader, deadline: Deadline) -> Result<Config, Status> {
    let order = AnalyzeOrder::try_from(header.order)
        .map_err(|_| invalid(format!("order {}: not ANALYZE_ORDER_INPUT or ANALYZE_ORDER_COMPLETION", header.order)))?;
    let asked_inflight =
        crate::stream::capped("max_inflight", header.max_inflight, MAX_INFLIGHT_ITEMS_PER_STREAM as u64)?;
    let asked_linger =
        crate::stream::capped("batch_linger_ms", header.batch_linger_ms, MAX_BATCH_LINGER.as_millis() as u64)?;
    Ok(Config {
        order,
        window: if asked_inflight == 0 { MAX_INFLIGHT_ITEMS_PER_STREAM } else { asked_inflight as usize },
        linger: if asked_linger == 0 { DEFAULT_BATCH_LINGER } else { Duration::from_millis(asked_linger) },
        deadline,
    })
}

/// Serves one AnalyzeStream call: reads the header, then hands the
/// rest to the reader and the engine, whose answers fill the bounded
/// response channel the client reads. `input` is the mark of
/// `inbound`'s body.
pub(crate) async fn start(
    state: Arc<State>,
    mut inbound: Streaming<AnalyzeStreamRequest>,
    sink: Option<Arc<SinkForwarder>>,
    deadline: Deadline,
    input: InputFailed,
) -> Reply<AnswerStream> {
    deadline.check()?;
    let first = match deadline.stop_at() {
        Some(at) => tokio::select! {
            biased;
            m = inbound.message() => m,
            () = tokio::time::sleep_until(at) => return Err(deadline_status()),
        },
        None => inbound.message().await,
    };
    let header = match first {
        Err(e) => return Err(e),
        Ok(None) => return Err(invalid("the stream's first message must be the header")),
        Ok(Some(crate::proto::result::AnalyzeStreamRequest { kind: Some(Kind::Header(h)) })) => h,
        Ok(Some(_)) => return Err(invalid("the stream's first message must be the header")),
    };
    let config = config(header, deadline)?;
    let window = config.window;
    let shared: Arc<Shared> = state.stream.clone();
    let stream_guard = state.metrics.track_stream();
    let stream_items = Arc::new(Semaphore::new(MAX_QUEUED_ITEMS_PER_STREAM));
    let stream_bytes = Arc::new(Semaphore::new(MAX_QUEUED_BYTES_PER_STREAM));
    let (work_tx, work_rx) = mpsc::channel(MAX_QUEUED_ITEMS_PER_STREAM);
    let (answers_tx, answers_rx) = mpsc::channel(window);
    let dead = Dead::new();
    let reader = Reader {
        state: state.clone(),
        shared: shared.clone(),
        stream_items,
        stream_bytes,
        work: work_tx,
        dead: dead.clone(),
    };
    tokio::spawn(reader.run(inbound, input));
    engine::start(shared, config, work_rx, answers_tx, dead);
    let answers = ReceiverStream::new(answers_rx);
    match sink {
        // Each answer is offered to the sink as the client is handed it.
        Some(sink) => Ok(Response::new(Box::pin(TrackedStream::new(
            answers.map(move |a| {
                if let Ok(answer) = &a {
                    sink.offer(answer);
                }
                a
            }),
            stream_guard,
        )))),
        None => Ok(Response::new(Box::pin(TrackedStream::new(answers, stream_guard)))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_default_to_the_model() {
        let o = options(None).unwrap();
        assert_eq!((o.truncate, o.max_tokens, o.prompt_role, o.normalize, o.pooling, o.output_dim), (0, 0, 0, 0, 0, 0));
        let o = options(Some(&AnalyzeOptions { truncate: 3, prompt_role: 2, ..Default::default() })).unwrap();
        assert_eq!((o.truncate, o.prompt_role), (3, 2));
    }

    #[test]
    fn an_unknown_option_value_is_the_documents_own_refusal() {
        let e = options(Some(&AnalyzeOptions { truncate: 9, ..Default::default() })).unwrap_err();
        assert_eq!(e.code, TURBO_E_INVALID_ENUM);
        assert!(e.message.contains("truncate"), "{e:?}");
        let e = options(Some(&AnalyzeOptions { pooling: 9, ..Default::default() })).unwrap_err();
        assert!(e.message.contains("pooling"), "{e:?}");
    }

    #[test]
    fn the_header_knobs_fall_back_to_the_defaults() {
        let c = config(
            crate::proto::result::AnalyzeStreamHeader { order: 0, max_inflight: 0, batch_linger_ms: 0 },
            Deadline::none(),
        )
        .unwrap();
        assert_eq!(c.window, MAX_INFLIGHT_ITEMS_PER_STREAM);
        assert_eq!(c.linger, DEFAULT_BATCH_LINGER);
        let c = config(
            crate::proto::result::AnalyzeStreamHeader { order: 1, max_inflight: 1, batch_linger_ms: 5 },
            Deadline::none(),
        )
        .unwrap();
        assert_eq!((c.window, c.linger), (1, Duration::from_millis(5)));
        let e = config(
            crate::proto::result::AnalyzeStreamHeader { order: 2, max_inflight: 0, batch_linger_ms: 0 },
            Deadline::none(),
        )
        .unwrap_err();
        assert!(e.message().contains("order"), "{e:?}");
        let e = config(
            crate::proto::result::AnalyzeStreamHeader {
                order: 0,
                max_inflight: (MAX_INFLIGHT_ITEMS_PER_STREAM + 1) as u32,
                batch_linger_ms: 0,
            },
            Deadline::none(),
        )
        .unwrap_err();
        assert!(e.message().contains("max_inflight"), "{e:?}");
    }
}
