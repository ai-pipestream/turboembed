//! A ModelInfer answer from a result: the response a call builds from
//! its own result, and the one a batched call builds from its rows of a
//! shared result (docs/grpc.md, Request batching). Both go through the
//! same code, so a batched answer is spelled like an unbatched one.

use std::collections::HashMap;
use std::ops::Range;

use bytes::Bytes;
use turbo::quantize::Quantization;
use turbo::{
    TURBO_DTYPE_F32, TURBO_DTYPE_U8, TURBO_PLACE_HOST, TURBO_PLACE_PINNED, TURBO_PLACE_SHARED, turbo_result_info,
};

use super::row_tokens::RowCounts;
use super::{datatype, int, result_parameters, zero_rows};
use crate::api::{Failure, Output, Result, TURBO_E_INTERNAL};
use crate::infer_outputs::{self, Coded};
use crate::proto::ModelInferResponse;
use crate::proto::model_infer_response::InferOutputTensor;
use crate::state::{Loaded, Served};

/// The protocol's datatype of a result, or the refusal for one it has no
/// name for.
pub(crate) fn datatype_of(info: &turbo_result_info) -> Result<&'static str> {
    datatype(info.dtype).ok_or_else(|| {
        Failure::new(TURBO_E_INTERNAL, 0, format!("the result's dtype {} has no datatype in the protocol", info.dtype))
    })
}

/// What an embedding request's rows were made of, for its answer.
pub(crate) enum Rows {
    /// Text rows, counted by the tokenizer pass.
    Text(RowCounts),
    /// The caller's own token rows: the positions their mask keeps.
    Tokens(u64),
}

/// An embedding answer: `data` holds `info.batch` rows.
pub(crate) fn embed(
    served: &Served,
    loaded: &Loaded,
    id: String,
    info: &turbo_result_info,
    rows: Rows,
    data: Bytes,
) -> Result<ModelInferResponse> {
    let mut parameters = result_parameters(info);
    let input_tokens = match &rows {
        Rows::Text(counts) => counts.tokens,
        Rows::Tokens(tokens) => *tokens,
    };
    parameters.insert("input_tokens".into(), int(input_tokens));
    if let Rows::Text(counts) = rows {
        parameters.insert("truncated_rows".into(), int(counts.truncated as u64));
        parameters.insert("empty_rows".into(), int(counts.empty as u64));
    }
    let datatype = datatype_of(info)?;
    if let Some(zero) = zero_rows::count(data.as_ref(), info.dtype, info.batch as usize) {
        parameters.insert("zero_rows".into(), int(zero as u64));
    }
    Ok(ModelInferResponse {
        model_name: served.name.clone(),
        model_version: loaded.revision.clone(),
        id,
        parameters,
        outputs: vec![InferOutputTensor {
            name: "vectors".into(),
            datatype: datatype.into(),
            // Packed bits are a row's bytes wide; the `dim` parameter
            // still counts dimensions.
            shape: vec![
                info.batch as i64,
                if info.dtype == TURBO_DTYPE_U8 { info.dim.div_ceil(8) } else { info.dim } as i64,
            ],
            parameters: HashMap::new(),
            contents: None,
        }],
        raw_output_contents: vec![data],
    })
}

/// An embedding answer for a request that names a code output (docs/kserve.md,
/// Several outputs from one run): `data` holds the F32 run's `info.batch` rows, and each output
/// the request names is those rows as it names them, in its order. The
/// response parameters are the run's, as for `vectors` alone.
pub(crate) fn embed_coded(
    served: &Served,
    loaded: &Loaded,
    id: String,
    info: &turbo_result_info,
    rows: Rows,
    data: Bytes,
    coded: &Coded,
) -> Result<ModelInferResponse> {
    let (batch, dim) = (info.batch as usize, info.dim as usize);
    if info.dtype != TURBO_DTYPE_F32 || data.len() != batch * dim * 4 {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!(
                "a coded request's run gave dtype {} in {} bytes, not F32 [{batch}, {dim}]",
                info.dtype,
                data.len()
            ),
        ));
    }
    let ranges = coded.int8_ranges.as_ref().map_or(&[][..], |r| &r.values[..]);
    if coded.outputs.iter().any(|(_, q)| *q == Quantization::Int8) && ranges.len() != 2 * dim {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("int8 ranges of {} values for vectors {dim} wide, past the write's check", ranges.len()),
        ));
    }
    let mut answer = embed(served, loaded, id, info, rows, data.clone())?;
    answer.outputs.clear();
    answer.raw_output_contents.clear();
    for &(name, q) in &coded.outputs {
        let (datatype, cols, bytes) = match q {
            Quantization::F32 => ("FP32", dim, data.clone()),
            Quantization::Int8 => ("INT8", dim, Bytes::from(infer_outputs::codes(q, &data, dim, ranges))),
            Quantization::UBinary => ("UINT8", dim.div_ceil(8), Bytes::from(infer_outputs::codes(q, &data, dim, &[]))),
        };
        answer.outputs.push(InferOutputTensor {
            name: name.into(),
            datatype: datatype.into(),
            shape: vec![batch as i64, cols as i64],
            parameters: HashMap::new(),
            contents: None,
        });
        answer.raw_output_contents.push(bytes);
    }
    Ok(answer)
}

/// A whole result copied out of its session, so the session can go back
/// to its pool before the answers are sent: the result's info once its
/// bytes are read, and the bytes.
pub(crate) fn read_all(result: &Output) -> Result<(turbo_result_info, Bytes)> {
    let first = result.info()?;
    let data = match first.placement {
        TURBO_PLACE_HOST | TURBO_PLACE_PINNED | TURBO_PLACE_SHARED if first.bytes > 0 => {
            let buffer = result.buffer()?;
            let ptr = buffer.host_ptr()?;
            // The buffer is alive for the copy, and holds `bytes` bytes.
            Bytes::copy_from_slice(unsafe { std::slice::from_raw_parts(ptr, first.bytes as usize) })
        }
        TURBO_PLACE_HOST | TURBO_PLACE_PINNED | TURBO_PLACE_SHARED => Bytes::new(),
        _ => Bytes::from(result.read(first.bytes)?),
    };
    Ok((result.info()?, data))
}

/// The rows `rows` of a shared result as a result of their own: its info
/// with those rows' count and bytes, and their bytes. The transfer and
/// allocation counts stay the shared pass's.
pub(crate) fn rows_of(
    info: &turbo_result_info,
    data: &Bytes,
    rows: Range<usize>,
) -> Result<(turbo_result_info, Bytes)> {
    let batch = info.batch as usize;
    if batch == 0 || rows.end > batch || data.len() as u64 != info.bytes || !data.len().is_multiple_of(batch) {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("rows {rows:?} of a result of {batch} rows in {} bytes", data.len()),
        ));
    }
    let row = data.len() / batch;
    let part = data.slice(rows.start * row..rows.end * row);
    let info = turbo_result_info { batch: rows.len() as u32, bytes: part.len() as u64, ..*info };
    Ok((info, part))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_a_shared_result_are_cut_at_row_bounds_or_refused() {
        let mut info: turbo_result_info = unsafe { std::mem::zeroed() };
        (info.batch, info.dim, info.bytes) = (3, 2, 6);
        let data = Bytes::from_static(&[1, 2, 3, 4, 5, 6]);
        let (part, bytes) = rows_of(&info, &data, 1..3).unwrap();
        assert_eq!((part.batch, part.bytes, &bytes[..]), (2, 4, &[3, 4, 5, 6][..]));
        assert_eq!(rows_of(&info, &data, 2..4).unwrap_err().code, TURBO_E_INTERNAL);
        let short = Bytes::from_static(&[1, 2, 3, 4, 5]);
        assert_eq!(rows_of(&info, &short, 0..1).unwrap_err().code, TURBO_E_INTERNAL);
    }
}
