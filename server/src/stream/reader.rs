//! One stream's reader (issue #722): the request messages after the
//! header, admitted through the advertised queue caps and validated.
//! Every message, a failure included, takes its queue room before it
//! reaches the engine, so the caps bound failures and results alike; a
//! document over a byte cap refuses at once, naming the limit, without
//! waiting for room it can never take. A document past the caps does
//! not error the stream: the reader waits, and stops waiting the
//! moment the stream dies, so a fast client is held by backpressure
//! alone and a cancelled stream leaks nothing it had not yet handed
//! over.
//!
//! tonic gives the reader a client's cancel as the end of the input,
//! the same `Ok(None)` as a half-close, so the reader asks the body's
//! [`InputFailed`] which one it was given: a half-close drains what is
//! queued, a cancel drops it (#2711).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use tokio::sync::{Semaphore, mpsc};
use tonic::{Status, Streaming};

use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_UTF8};
use crate::proto::result::analyze_stream_request::Kind;
use crate::proto::result::{AnalyzeDocument, AnalyzeOutput, AnalyzeStreamRequest, InputBinding};
use crate::results::typed::identity::check_binding;
use crate::state::State;
use crate::stream::handler;
use crate::stream::input::InputFailed;
use crate::stream::run::Doc;
use crate::stream::{
    Dead, Envelope, MAX_QUEUED_BYTES_PER_STREAM, Room, Shared, admit, admit_refusal, bound_retained_id, over_byte_cap,
    over_bytes,
};

/// A document refused before it ran: its id, its binding as given, why,
/// and the room it holds.
type Refused = (String, Option<InputBinding>, Failure, Room);

/// Validates one document the way the single-document call validates
/// its model and options, and builds the work the scheduler queues.
/// The refusal is the document's own: it crosses as a failed answer,
/// tagged with the document's id, holding the room it was admitted
/// with, and the stream continues.
fn check(state: &State, d: AnalyzeDocument, mut room: Room) -> Result<Doc, Box<Refused>> {
    let id = d.id.clone();
    let checked: Result<_, Failure> = (|| {
        if d.id.is_empty() {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "id is empty"));
        }
        check_binding(d.binding.as_ref(), "binding")?;
        if d.model.is_empty() && d.output != AnalyzeOutput::DocumentGraph as i32 {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "model is empty"));
        }
        let resolved_model = if d.model.is_empty() {
            None
        } else if d.output == AnalyzeOutput::DocumentGraph as i32 {
            let served = state.ready_served(&d.model)?;
            let loaded = served.loaded.get().cloned();
            if let Some(l) = &loaded {
                room.bind_device(l.device);
            }
            Some((served, loaded))
        } else {
            let (served, loaded) = state.ready(&d.model, "")?;
            room.bind_device(loaded.device);
            if loaded.task != turbo::TURBO_TASK_EMBED {
                return Err(Failure::new(crate::api::TURBO_E_UNSUPPORTED_TASK, 0, "the model's task is not embed"));
            }
            Some((served, Some(loaded)))
        };
        let doc_opts = handler::doc_options(d.output, d.offsets, d.options.as_ref())?;
        let default_vocab = crate::vocabulary::ResolvedVocabulary::default();
        let base_vocab = resolved_model.as_ref().map_or(&default_vocab, |(served, _)| &served.vocabulary);
        let vocabulary = state.vocabulary_resolver.resolve_merged(base_vocab, d.vocabulary.as_ref())?;
        if doc_opts.output == AnalyzeOutput::DocumentGraph {
            if std::str::from_utf8(&d.text).is_err() {
                return Err(Failure::new(TURBO_E_INVALID_UTF8, 0, "document text is not valid UTF-8"));
            }
        } else if !matches!(doc_opts.output, AnalyzeOutput::Vectors | AnalyzeOutput::VectorCodes) {
            if std::str::from_utf8(&d.text).is_err() {
                return Err(Failure::new(TURBO_E_INVALID_UTF8, 0, "document text is not valid UTF-8"));
            }
            let (_, Some(loaded)) = resolved_model.as_ref().expect("model required for embed outputs") else {
                unreachable!()
            };
            let embed = loaded.embed()?;
            if doc_opts.output == AnalyzeOutput::MultiresVectors {
                embed.validate_multires(&doc_opts.embed, &doc_opts.multires)?;
            } else {
                embed.validate_options(doc_opts.output, &doc_opts.embed, doc_opts.sparse_top_k)?;
            }
        }
        if let Some(r) = &doc_opts.int8_ranges {
            let Some((_, Some(loaded))) = resolved_model.as_ref() else {
                return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 8, "int8_ranges requires a loaded embedding model"));
            };
            // The library reads 2 x the resolved width: the table must be that long.
            let o = &doc_opts.embed;
            let width = if o.output_dim == 0 { loaded.model.info()?.dim } else { o.output_dim };
            if r.len() != 2 * width as usize {
                return Err(Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    8,
                    format!(
                        "int8_ranges holds {} values and the vectors are {width} wide: 2 x {width} needed",
                        r.len()
                    ),
                ));
            }
        }
        Ok((resolved_model, doc_opts, vocabulary))
    })();
    let (resolved_model, doc_opts, vocabulary) = match checked {
        Ok(v) => v,
        Err(f) => return Err(Box::new((id, d.binding, f, room))),
    };
    let (loaded, model, version, batch_limit) = match resolved_model {
        Some((served, Some(loaded))) => {
            let batch_limit = loaded.slots[0].info.max_batch;
            let version = loaded.revision.clone();
            let model = served.name.clone();
            (Some(loaded), model, version, batch_limit)
        }
        Some((served, None)) => {
            let version = served
                .gliner
                .get()
                .map(|g| g.identity().revision.clone())
                .or_else(|| served.relations.get().map(|r| r.model().revision.clone()))
                .unwrap_or_default();
            (None, served.name.clone(), version, crate::stream::MAX_INFLIGHT_ITEMS_PER_STREAM as u32)
        }
        None => (None, String::new(), String::new(), crate::stream::MAX_INFLIGHT_ITEMS_PER_STREAM as u32),
    };
    Ok(Doc {
        seq: 0,
        id: d.id,
        binding: d.binding,
        text: d.text,
        opts: doc_opts.embed,
        int8_ranges: doc_opts.int8_ranges,
        output: doc_opts.output,
        offsets: doc_opts.offsets,
        sparse_top_k: doc_opts.sparse_top_k,
        sparse_floor: doc_opts.sparse_floor,
        multires: doc_opts.multires,
        token_stride: doc_opts.token_stride,
        vocabulary,
        loaded,
        model,
        version,
        batch_limit,
        room,
    })
}

/// How the reading of a stream's input ends.
enum Last {
    /// The half-close, the one clean end of the input.
    End,
    Abort(Status),
    /// The stream died first: nothing is left to tell the engine.
    Dead,
}

/// One stream's reader: what it validates and admits against, and where
/// it hands over.
pub(crate) struct Reader {
    pub(crate) state: Arc<State>,
    pub(crate) shared: Arc<Shared>,
    /// The stream's own queue room, in documents and in bytes.
    pub(crate) stream_items: Arc<Semaphore>,
    pub(crate) stream_bytes: Arc<Semaphore>,
    pub(crate) work: mpsc::Sender<Envelope>,
    pub(crate) dead: Arc<Dead>,
}

impl Reader {
    /// Reads and admits until the input closes, the client cancels, or
    /// the stream dies. `input` is the mark of `inbound`'s body. The
    /// envelope that ends the reading waits for room like any other:
    /// dropped, the engine would see a reader that ended without a
    /// word, and takes the closed channel for a reader that died.
    pub(crate) async fn run(self, mut inbound: Streaming<AnalyzeStreamRequest>, input: InputFailed) {
        while !self.dead.is_set() {
            let last = match self.next(&mut inbound, &input).await {
                Ok(document) => match self.admit(document).await {
                    Some(()) => continue,
                    None => return,
                },
                Err(Last::End) => Envelope::End,
                Err(Last::Abort(status)) => Envelope::Abort(status),
                Err(Last::Dead) => return,
            };
            let _ = self.work.send(last).await;
            return;
        }
    }

    /// The input's next document, or how the reading ends: with the
    /// half-close, with what aborts the stream, or with the stream's
    /// own death. A client that keeps its request open after the stream
    /// has ended is not waited for: the reader returns, the request is
    /// dropped, and the connection tells the client to stop sending
    /// (#2830).
    async fn next(
        &self,
        inbound: &mut Streaming<AnalyzeStreamRequest>,
        input: &InputFailed,
    ) -> Result<AnalyzeDocument, Last> {
        // The message is polled first: a message that is there is read
        // without a waiter being made for the stream's death, which is
        // made only when the reader really has to wait. A dead stream
        // still stops the reader, at the loop's check or at admission.
        let message = tokio::select! {
            biased;
            message = inbound.message() => message,
            () = self.dead.wait() => return Err(Last::Dead),
        };
        match message {
            Ok(Some(r)) => match r.kind {
                Some(Kind::Document(d)) => Ok(d),
                Some(Kind::Header(_)) => {
                    Err(Last::Abort(Status::invalid_argument("the header must be the stream's first message")))
                }
                None => Err(Last::Abort(Status::invalid_argument("a request message has no kind"))),
            },
            // The client cancelled: its reset ends the body in an error
            // that tonic hands over as the end of the input. What is
            // queued for this stream is dropped like any other failed
            // input's, where an end taken for a half-close would
            // dispatch it past the linger (#2711).
            Ok(None) if input.is_set() => {
                self.shared.cancelled.fetch_add(1, Ordering::Relaxed);
                Err(Last::Abort(Status::cancelled("the client cancelled the call")))
            }
            // The client half-closed: the documents in flight and
            // queued still answer.
            Ok(None) => Err(Last::End),
            // The input failed some other way: the client went away, or
            // a message broke a limit or did not decode. What is queued
            // for this stream is dropped, not drained, and the stream
            // ends with the input's own status, so a message over the
            // limit names the limit instead of passing for a cancel
            // (#2517).
            Err(status) => Err(Last::Abort(status)),
        }
    }

    /// Takes queue room for one document and hands it, or its refusal,
    /// to the engine. `None` once the stream died or the engine is gone.
    async fn admit(&self, mut document: AnalyzeDocument) -> Option<()> {
        let (shared, items, bytes_room) = (&self.shared, &self.stream_items, &self.stream_bytes);
        let id = document.id.clone();
        let binding_len = document.binding.as_ref().map_or(0, prost::Message::encoded_len);
        let vocab_len = document.vocabulary.as_ref().map_or(0, prost::Message::encoded_len);
        let bytes = document.text.len() + document.id.len() + document.model.len() + binding_len + vocab_len;
        // A document over a byte cap refuses at once, naming the limit,
        // but its refusal is admitted like anything else: one item and
        // the id's bytes, held until the answer is sent. Without that
        // room a flood of oversized documents would pile into the
        // ordered buffer past every cap. The retained id is bounded to
        // the stream's byte cap first, so the refusal holds exactly the
        // id bytes its room charges.
        if let Some((limit, _)) = over_byte_cap(bytes) {
            let failure = over_bytes(bytes, limit);
            let id = bound_retained_id(id);
            // The binding is echoed only when it fits the room the id took.
            let binding = document.binding.take().filter(|_| binding_len + id.len() <= MAX_QUEUED_BYTES_PER_STREAM);
            // The refused document is dropped before the refusal waits on
            // admission: while it waits, nothing here holds the document's
            // text or the id's original over-cap allocation.
            drop(document);
            let held = id.len() + binding.as_ref().map_or(0, |_| binding_len);
            let mut admit = Box::pin(admit_refusal(shared.clone(), items.clone(), bytes_room.clone(), held));
            let room = wait_room(&mut admit, &self.dead).await?;
            return self.work.send(Envelope::Failed { id, binding, failure, room: Some(room) }).await.ok();
        }
        let mut admit = Box::pin(admit(shared.clone(), items.clone(), bytes_room.clone(), bytes));
        let room = wait_room(&mut admit, &self.dead).await?;
        // Every admitted message holds its room from here on, the
        // failures included: the room frees where the answer frees.
        let envelope = match check(&self.state, document, room) {
            Ok(doc) => Envelope::Doc(doc),
            Err(failed) => {
                let (id, binding, failure, room) = *failed;
                Envelope::Failed { id, binding, failure, room: Some(room) }
            }
        };
        self.work.send(envelope).await.ok()
    }
}

/// Waits out an admission, or until the stream dies: an over-cap or
/// flooded admission never outlives the stream.
async fn wait_room(admit: &mut (impl std::future::Future<Output = Room> + Unpin), dead: &Arc<Dead>) -> Option<Room> {
    if dead.is_set() {
        return None;
    }
    tokio::select! {
        room = &mut *admit => Some(room),
        _ = dead.wait() => None,
    }
}

#[cfg(test)]
mod tests;
