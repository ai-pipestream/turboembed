//! One forward pass over the text rows of several ModelInfer calls
//! (docs/grpc.md, Request batching): the calls' rows are written back to
//! back, run once, and each call answers with its own rows, its own row
//! counts and the parameters it would have had alone. A call naming a
//! code output (`vectors_int8`, `vectors_ubinary`) shares the F32 pass
//! and codes only its own rows afterwards.

use turbo::turbo_text;

use super::{respond, row_tokens};
use crate::api::{Failure, Result, TURBO_E_INTERNAL};
use crate::batching::Member;
use crate::infer::{self, Rows};
use crate::proto::ModelInferResponse;
use crate::state::{Loaded, Served, Slot};

fn check_widths(loaded: &Loaded, members: &[Member], output_dim: u32) -> Result<()> {
    let mut width = None;
    for coded in members.iter().filter_map(|m| m.coded.as_ref()) {
        coded.check_width(|| match width {
            Some(w) => Ok(w),
            None => {
                let w = if output_dim == 0 { loaded.model.info()?.dim } else { output_dim };
                width = Some(w);
                Ok(w)
            }
        })?;
    }
    Ok(())
}

/// The embedding answers of `members`, in order, from one write and one
/// run on `slot`. Every member gives text rows and the same write
/// options: the batcher joins no others.
pub(crate) fn embed_members(
    served: &Served,
    loaded: &Loaded,
    slot: &Slot,
    members: &[Member],
    parents: &[Option<crate::otel::SpanParent>],
) -> Result<Vec<ModelInferResponse>> {
    let mut texts: Vec<turbo_text> = Vec::new();
    let mut spans = Vec::with_capacity(members.len());
    let mut opts = None;
    for m in members {
        let plan = infer::plan(&m.req)?;
        let Rows::Texts(rows, _) = plan.rows else {
            return Err(Failure::new(TURBO_E_INTERNAL, 0, "a batched request gives token rows"));
        };
        if plan.int8_ranges.is_some() {
            return Err(Failure::new(TURBO_E_INTERNAL, 0, "a batched write carries its own int8_ranges"));
        }
        spans.push(texts.len()..texts.len() + rows.len());
        texts.extend(rows);
        opts.get_or_insert(plan.opts);
    }
    let opts = opts.ok_or_else(|| Failure::new(TURBO_E_INTERNAL, 0, "a batch of no requests"))?;
    check_widths(loaded, members, opts.output_dim)?;
    let tok = crate::otel::SpanParent::open_all(parents, "tokenization");
    slot.session.write_text(&texts, &opts)?;
    for coded in members.iter().filter_map(|m| m.coded.as_ref()) {
        coded.check_table()?;
    }
    // Read before the run, which holds the session's result.
    let tokens = slot.session.row_tokens(texts.len())?;
    drop(tok);
    if tokens.len() != texts.len() {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("{} row token counts for {} texts", tokens.len(), texts.len()),
        ));
    }
    let mut exec = crate::otel::SpanParent::open_all(parents, "device_execution");
    for span in &mut exec {
        span.attr_str("device.backend", loaded.device_label.backend);
        span.attr_str("device.name", loaded.device_label.device.to_string());
        span.attr_int("batch.size", texts.len() as i64);
    }
    let result = slot.run(texts.len())?;
    drop(exec);
    let (info, data) = respond::read_all(&result)?;
    drop(result);
    let enc = crate::otel::SpanParent::open_all(parents, "result_encoding");
    let answers: Result<Vec<_>> = members
        .iter()
        .zip(spans)
        .map(|(m, span)| {
            let counts = row_tokens::row_counts(&tokens[span.clone()], span.len())?;
            let (info, data) = respond::rows_of(&info, &data, span)?;
            let rows = respond::Rows::Text(counts);
            match &m.coded {
                None => respond::embed(served, loaded, m.req.id.clone(), &info, rows, data),
                Some(coded) => respond::embed_coded(served, loaded, m.req.id.clone(), &info, rows, data, coded),
            }
        })
        .collect();
    drop(enc);
    answers
}
