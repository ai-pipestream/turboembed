// Vectors as the page reads and compares them: an embedding reply's raw
// bytes as rows of numbers, the cosine between two rows, and the matrix
// of every pair. The Embed tab and the lessons' run blocks share these.

import type { ModelInferResponse } from "./gen/open_inference_grpc_pb.js";

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let d = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    d += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  // A vector of zeros compares as 0. A vector that holds no number gives
  // no number, not a score that looks like a real one.
  return na === 0 || nb === 0 ? 0 : d / Math.sqrt(na * nb);
}

export function matrix(vectors: number[][]): number[][] {
  return vectors.map((a) => vectors.map((b) => cosine(a, b)));
}

/** A half-precision float from its bits. */
function half(bits: number): number {
  const s = bits & 0x8000 ? -1 : 1;
  const e = (bits >> 10) & 0x1f;
  const f = bits & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

/** The reply's vectors, rows of the output's shape, from its raw little-endian bytes. */
export function vectorsOf(reply: ModelInferResponse, expectedRows?: number): number[][] {
  const out = reply.outputs[0];
  const raw = reply.rawOutputContents[0];
  if (!out || !raw) throw new Error("the reply has no vectors");
  const [rows, dim] = out.shape.map(Number);
  if (out.shape.length !== 2 || !Number.isSafeInteger(rows) || !Number.isSafeInteger(dim) || rows <= 0 || dim <= 0) {
    throw new Error("Expected a matrix of vectors with a positive row count and width.");
  }
  if (expectedRows !== undefined && rows !== expectedRows) throw new Error(`Expected ${expectedRows} ${expectedRows === 1 ? "row" : "rows"}, received ${rows}.`);
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const width = out.datatype === "FP32" ? 4 : out.datatype === "FP16" || out.datatype === "BF16" ? 2 : 0;
  if (!width) throw new Error(`vectors in ${out.datatype} are not shown`);
  if (raw.byteLength !== rows * dim * width) throw new Error(`${raw.byteLength} bytes for a ${rows}x${dim} ${out.datatype} tensor`);
  const v: number[][] = [];
  for (let r = 0; r < rows; r++) {
    const row: number[] = [];
    for (let c = 0; c < dim; c++) {
      const at = (r * dim + c) * width;
      if (out.datatype === "FP32") row.push(dv.getFloat32(at, true));
      else if (out.datatype === "FP16") row.push(half(dv.getUint16(at, true)));
      else {
        const f = new DataView(new ArrayBuffer(4));
        f.setUint16(0, dv.getUint16(at, true), false);
        row.push(f.getFloat32(0, false));
      }
    }
    v.push(row);
  }
  return v;
}
