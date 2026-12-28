// Upload bodies for the demo's PUT endpoints (docs/demo.md, Uploads):
// Connect envelope frames of binary protobuf built with the generated
// types, as Blobs, so a file is streamed from disk and never read into
// memory. A file's bytes become a string field by writing the field's
// tag and length in front of them.
//
// The demo says its real message and stream limits in
// DemoService/Describe, which state.ts hands to useAdvertisedLimits: the
// builders cut to those once known, and to the standalone demo's
// defaults before that or when an advertised value is not usable.

import { create, toBinary, type MessageInitShape } from "@bufbuild/protobuf";
import {
  ImportDictionaryHeaderSchema,
  LearnVocabularyDocumentSchema,
  LearnVocabularyHeaderSchema,
} from "./gen/turbo_vocabulary_pb.js";
import { IndexDocumentRequestSchema } from "./gen/turbo_search_pb.js";

/** Room for the field an upload wraps a header or document in, as the bridge counts it (turbo-web/src/limits.rs). */
const WRAP_BYTES = 16;

/** The standalone demo's per-frame limit: its 64 MiB message limit less the wrapping room. */
export const MAX_FRAME_BYTES = (64 << 20) - WRAP_BYTES;

/** The standalone demo's cap on one upload: the server's default --max-stream-bytes, 2 GiB. */
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024;

/** The size the bridge cuts a dictionary's raw bytes into when the frame limit allows it (turbo-web/src/limits.rs). */
const CHUNK_BYTES = 4 << 20;

/**
 * Protobuf's ceiling on one message, 2 GiB: the most an advertised
 * message limit may be. It holds one frame, not an upload: an upload is
 * many frames, each a message of its own, so its cap may pass 2 GiB.
 */
const MAX_MESSAGE_BYTES = 2 * 1024 * 1024 * 1024;

/** The standalone demo's message limit; MAX_FRAME_BYTES leaves the wrapping room out of it. */
const MAX_REQUEST_BYTES = MAX_FRAME_BYTES + WRAP_BYTES;

/** Bytes the Blob constructor takes. */
type Bytes = Uint8Array<ArrayBuffer>;

/** A message's binary form; protobuf-es always writes to a fresh ArrayBuffer. */
function bytes(b: Uint8Array): Bytes {
  return b as Bytes;
}

/** A document's text, typed in or a file. */
export type Text = string | Blob;

/** The caps the builders cut to: what Describe advertised once known, else the standalone defaults. */
let requestBytes = MAX_REQUEST_BYTES;
let frameBytes = MAX_FRAME_BYTES;
let uploadBytes = MAX_UPLOAD_BYTES;

/** The caps in force: the most one frame may hold, and the most one upload may be. */
export function current(): { frameBytes: number; uploadBytes: number } {
  return { frameBytes, uploadBytes };
}

/** One advertised message limit as a byte count the builders can use, or null when it is not one. */
function usable(value: bigint | number | undefined, ceiling: number): number | null {
  if (value === undefined) return null;
  const n = typeof value === "bigint" ? Number(value) : value;
  return Number.isSafeInteger(n) && n > 0 && n <= ceiling ? n : null;
}

/**
 * The advertised cap on one upload as a byte count, or null when it is
 * not one. It has no ceiling of its own: a cap past the largest size a
 * Blob can report is that size, which no upload passes.
 */
function uploadCap(value: bigint | number | undefined): number | null {
  if (typeof value === "bigint") {
    if (value <= 0n) return null;
    return value > BigInt(Number.MAX_SAFE_INTEGER) ? Number.MAX_SAFE_INTEGER : Number(value);
  }
  return value !== undefined && Number.isSafeInteger(value) && value > 0 ? value : null;
}

/**
 * Puts the demo's advertised limits (Describe's max_request_bytes and
 * max_stream_bytes) in force, so the page cuts its frames and uploads to
 * what the demo actually forwards instead of the standalone defaults,
 * also when the server was started with a stream cap over 2 GiB. A side
 * the demo did not advertise, or advertised as something that is not a
 * positive byte count, keeps its default, and so does a message limit
 * over protobuf's 2 GiB ceiling on one message. A message limit under
 * the wrapping room gives a frame limit of zero, as the bridge's own
 * framing does (turbo-web/src/limits.rs).
 */
export function useAdvertisedLimits(maxRequestBytes?: bigint | number, maxStreamBytes?: bigint | number): void {
  const request = usable(maxRequestBytes, MAX_MESSAGE_BYTES) ?? MAX_REQUEST_BYTES;
  const stream = uploadCap(maxStreamBytes) ?? MAX_UPLOAD_BYTES;
  requestBytes = request;
  frameBytes = Math.max(0, request - WRAP_BYTES);
  uploadBytes = stream;
}

/** The five-byte envelope prefix of an uncompressed frame of `n` bytes. */
export function prefix(n: number): Bytes {
  if (n > frameBytes) throw new RangeError(`a frame of ${n} bytes is over the ${frameBytes} byte limit`);
  const p = new Uint8Array(5);
  new DataView(p.buffer).setUint32(1, n, false);
  return p;
}

/** One frame holding `message`. */
export function envelope(message: Uint8Array): Bytes {
  const out = new Uint8Array(5 + message.length);
  out.set(prefix(message.length));
  out.set(message, 5);
  return out;
}

/** `n` as a protobuf varint. */
export function varint(n: number): Bytes {
  const out: number[] = [];
  let v = n;
  while (v >= 0x80) {
    out.push((v % 0x80) | 0x80);
    v = Math.floor(v / 0x80);
  }
  out.push(v);
  return Uint8Array.from(out);
}

/** The tag and length of length-delimited field `field` holding `n` bytes. */
function fieldHead(field: number, n: number): Bytes {
  const tag = varint(field * 8 + 2);
  const len = varint(n);
  const out = new Uint8Array(tag.length + len.length);
  out.set(tag);
  out.set(len, tag.length);
  return out;
}

/** One frame: `head` (a message's bytes, possibly empty), then field `field` holding `text`. Also its payload size. */
function textFrame(head: Bytes, field: number, text: Blob): { parts: BlobPart[]; size: number } {
  const fh = fieldHead(field, text.size);
  const size = head.length + fh.length + text.size;
  return { parts: [prefix(size), head, fh, text], size };
}

/**
 * What the bridge sends on for a header, document or chunk of `n` bytes.
 * It wraps each in its request's oneof field, so the message it forwards
 * is the field's one-byte tag, the length and the `n` bytes, behind
 * gRPC's five-byte prefix (turbo-web/src/frames.rs).
 */
function wrapped(n: number): number {
  const message = 1 + varint(n).length + n;
  // A zero frame limit still allows an empty frame; the wrapper itself
  // must fit the effective message cap, even for an empty payload.
  if (message > requestBytes) throw new RangeError(`the wrapped message is over the ${requestBytes} byte limit`);
  return 5 + message;
}

/**
 * The parts as one body, refused over the cap in force. The cap is on
 * what the bridge forwards, which is `forwarded` bytes when it wraps or
 * cuts what it reads and the body's own size when it does not. The
 * bridge also refuses a body that is itself over the cap.
 */
function body(parts: BlobPart[], forwarded = 0): Blob {
  const b = new Blob(parts, { type: "application/octet-stream" });
  const sent = Math.max(b.size, forwarded);
  if (sent > uploadBytes) throw new RangeError(`the upload is ${sent} bytes as forwarded, over the ${uploadBytes} byte cap`);
  return b;
}

/**
 * ImportDictionary: the header frame, then the dictionary's raw bytes.
 * The bridge wraps the header and cuts the raw bytes into wrapped chunks
 * of 4 MiB, or of the frame limit when that is smaller.
 */
export function importBody(header: MessageInitShape<typeof ImportDictionaryHeaderSchema>, file: Blob): Blob {
  const head = toBinary(ImportDictionaryHeaderSchema, create(ImportDictionaryHeaderSchema, header));
  const chunk = Math.min(CHUNK_BYTES, frameBytes);
  if (file.size > 0 && chunk === 0) throw new RangeError("the frame limit leaves no room for a dictionary chunk");
  const whole = chunk === 0 ? 0 : Math.floor(file.size / chunk);
  const rest = file.size - whole * chunk;
  const forwarded = wrapped(head.length) + whole * wrapped(chunk) + (rest > 0 ? wrapped(rest) : 0);
  return body([envelope(head), file], forwarded);
}

/** LearnVocabulary: the header frame, then one document frame per text. The bridge wraps each. */
export function learnBody(header: MessageInitShape<typeof LearnVocabularyHeaderSchema>, docs: Text[]): Blob {
  const head = toBinary(LearnVocabularyHeaderSchema, create(LearnVocabularyHeaderSchema, header));
  const parts: BlobPart[] = [envelope(head)];
  let forwarded = wrapped(head.length);
  for (const d of docs) {
    if (typeof d === "string") {
      const doc = toBinary(LearnVocabularyDocumentSchema, create(LearnVocabularyDocumentSchema, { text: d }));
      parts.push(envelope(doc));
      forwarded += wrapped(doc.length);
    } else {
      const frame = textFrame(new Uint8Array(0), 1, d);
      parts.push(...frame.parts);
      forwarded += wrapped(frame.size);
    }
  }
  return body(parts, forwarded);
}

/** IndexDocuments: one IndexDocumentRequest frame per document. The bridge forwards each as it is. */
export function indexBody(index: string, docs: { id: string; text: Text }[]): Blob {
  const parts: BlobPart[] = [];
  for (const d of docs) {
    if (typeof d.text === "string") {
      const m = create(IndexDocumentRequestSchema, { indexName: index, docId: d.id, text: d.text });
      parts.push(envelope(toBinary(IndexDocumentRequestSchema, m)));
    } else {
      const head = bytes(toBinary(IndexDocumentRequestSchema, create(IndexDocumentRequestSchema, { indexName: index, docId: d.id })));
      parts.push(...textFrame(head, 3, d.text).parts);
    }
  }
  return body(parts);
}
