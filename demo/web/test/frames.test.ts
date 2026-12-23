// The upload bodies decode, frame by frame, to the messages they stand
// for, whether a text was typed or is a file.

import { test } from "node:test";
import assert from "node:assert/strict";
import { fromBinary } from "@bufbuild/protobuf";
import { ImportDictionaryHeaderSchema, LearnVocabularyDocumentSchema, LearnVocabularyHeaderSchema } from "../src/gen/turbo_vocabulary_pb.js";
import { IndexDocumentRequestSchema } from "../src/gen/turbo_search_pb.js";
import { MAX_FRAME_BYTES, MAX_UPLOAD_BYTES, current, envelope, importBody, indexBody, learnBody, prefix, useAdvertisedLimits, varint } from "../src/frames.js";

async function frames(b: Blob): Promise<Uint8Array[]> {
  const all = new Uint8Array(await b.arrayBuffer());
  const out: Uint8Array[] = [];
  let at = 0;
  while (at < all.length) {
    assert.equal(all[at], 0, "an uncompressed frame");
    const n = new DataView(all.buffer, at + 1, 4).getUint32(0, false);
    out.push(all.subarray(at + 5, at + 5 + n));
    at += 5 + n;
  }
  assert.equal(at, all.length, "no bytes after the last frame");
  return out;
}

const file = (s: string) => new Blob([s]);

test("varints", () => {
  assert.deepEqual([...varint(0)], [0]);
  assert.deepEqual([...varint(127)], [127]);
  assert.deepEqual([...varint(300)], [0xac, 0x02]);
  assert.deepEqual([...varint(2 ** 31)], [0x80, 0x80, 0x80, 0x80, 0x08]);
});

test("a frame over the limit is refused", () => {
  useAdvertisedLimits(undefined, undefined);
  assert.throws(() => prefix(MAX_FRAME_BYTES + 1), RangeError);
  assert.deepEqual([...envelope(new Uint8Array([9]))], [0, 0, 0, 0, 1, 9]);
});

test("the advertised limits replace the standalone caps", () => {
  useAdvertisedLimits(undefined, undefined);
  // Raised by Describe: a frame over the old default but under the
  // advertised message limit builds now, and one over the raised limit
  // is refused.
  useAdvertisedLimits(BigInt(128 << 20), BigInt(1 << 30));
  assert.deepEqual(current(), { frameBytes: (128 << 20) - 16, uploadBytes: 1 << 30 });
  prefix(64 << 20);
  assert.throws(() => prefix((128 << 20) - 16 + 1), RangeError);
});

// The bridge's own count of these three bodies is pinned in
// turbo-web/src/frames.rs (the_stream_cap_is_on_what_is_forwarded), from
// the same bytes: the numbers here and there move together.
test("a stream cap is on what the bridge forwards for a wrapped upload, at the byte", async () => {
  // An empty LearnVocabularyHeader is a 5 byte frame, and a 52 byte typed
  // document is a 54 byte message in a 59 byte frame: a 64 byte body.
  // The bridge wraps each in its oneof field, two bytes more per frame,
  // and counts the 68 bytes it sends on.
  useAdvertisedLimits(undefined, 68);
  const learn = learnBody({}, ["x".repeat(52)]);
  assert.equal(learn.size, 64);
  const text = [...new TextEncoder().encode("x".repeat(52))];
  assert.deepEqual([...new Uint8Array(await learn.arrayBuffer())], [0, 0, 0, 0, 0, 0, 0, 0, 0, 54, 0x0a, 52, ...text]);
  assert.throws(() => learnBody({}, ["x".repeat(53)]), /69 bytes as forwarded, over the 68 byte cap/);
  // A file is framed like typed text and counted the same.
  assert.equal(learnBody({}, [file("x".repeat(52))]).size, 64);
  assert.throws(() => learnBody({}, [file("x".repeat(53))]), /69 bytes as forwarded/);
  useAdvertisedLimits(undefined, 67);
  assert.throws(() => learnBody({}, ["x".repeat(52)]), /68 bytes as forwarded, over the 67 byte cap/);
  // The body's own 64 bytes fit a cap of 64, and the bridge would refuse it.
  useAdvertisedLimits(undefined, 64);
  assert.throws(() => learnBody({}, ["x".repeat(52)]), RangeError);
});

test("a dictionary's raw bytes are counted as the chunks the bridge cuts", () => {
  // A 24 byte message limit leaves an 8 byte frame, so 20 raw bytes go on
  // as chunks of 8, 8 and 4. With the wrapped empty header that is
  // 7 + 15 + 15 + 11 = 48 bytes for a 25 byte body.
  useAdvertisedLimits(24, 48);
  assert.equal(importBody({}, file("r".repeat(20))).size, 25);
  assert.throws(() => importBody({}, file("r".repeat(21))), /49 bytes as forwarded/);
  useAdvertisedLimits(24, 47);
  assert.throws(() => importBody({}, file("r".repeat(20))), /48 bytes as forwarded, over the 47 byte cap/);
  // At the default frame limit a chunk is 4 MiB, whose length takes four
  // bytes: two whole chunks and three bytes behind a two byte header.
  const chunk = 4 << 20;
  const sent = 9 + 2 * (5 + 5 + chunk) + 10;
  const raw = new Blob([new Uint8Array(2 * chunk + 3)]);
  useAdvertisedLimits(undefined, sent);
  assert.equal(importBody({ hasHeaderRow: true }, raw).size, 5 + 2 + 2 * chunk + 3);
  useAdvertisedLimits(undefined, sent - 1);
  assert.throws(() => importBody({ hasHeaderRow: true }, raw), new RegExp(`${sent} bytes as forwarded`));
  // No frame limit, no chunk: nothing but an empty file fits.
  useAdvertisedLimits(8, undefined);
  importBody({}, file(""));
  assert.throws(() => importBody({}, file("r")), /no room for a dictionary chunk/);
  useAdvertisedLimits(undefined, undefined);
});

test("an index upload is forwarded as it is, so its cap is its size", () => {
  useAdvertisedLimits(undefined, undefined);
  const docs = [{ id: "a", text: "one" }, { id: "b", text: file("two") }];
  const size = indexBody("i", docs).size;
  useAdvertisedLimits(undefined, size);
  assert.equal(indexBody("i", docs).size, size);
  useAdvertisedLimits(undefined, size - 1);
  assert.throws(() => indexBody("i", docs), new RegExp(`${size} bytes as forwarded, over the ${size - 1} byte cap`));
  useAdvertisedLimits(undefined, undefined);
});

test("a message limit under the wrapping room gives a zero frame limit, as the bridge", () => {
  useAdvertisedLimits(8n, undefined);
  assert.deepEqual(current(), { frameBytes: 0, uploadBytes: MAX_UPLOAD_BYTES });
  prefix(0);
  assert.throws(() => prefix(1), RangeError);
  useAdvertisedLimits(undefined, undefined);
});

// The bridge's empty_wrapped_headers_require_two_message_bytes
// pins the same minimum wrapped-message boundary.
test("a positive one-byte cap refuses even empty wrapped messages, but two bytes suffice", () => {
  try {
    useAdvertisedLimits(1, 100);
    assert.throws(() => importBody({}, file("")), /wrapped message.*1 byte/);
    assert.throws(() => learnBody({}, []), /wrapped message.*1 byte/);
    // An unwrapped zero-payload IndexDocumentRequest is still one five-byte frame.
    assert.equal(indexBody("", [{ id: "", text: "" }]).size, 5);
    useAdvertisedLimits(2, 100);
    assert.equal(importBody({}, file("")).size, 5);
    assert.equal(learnBody({}, [""]).size, 10);
    assert.equal(indexBody("", [{ id: "", text: "" }]).size, 5);
    assert.throws(() => importBody({}, file("r")), /no room for a dictionary chunk/);
    assert.throws(() => learnBody({}, ["r"]), /over the 0 byte limit/);
    assert.throws(() => learnBody({}, [file("r")]), /over the 0 byte limit/);
    useAdvertisedLimits(2, 7);
    assert.equal(learnBody({}, []).size, 5);
    assert.equal(importBody({}, file("")).size, 5);
    useAdvertisedLimits(2, 6);
    assert.throws(() => importBody({}, file("")), /7 bytes as forwarded/);
    assert.throws(() => learnBody({}, []), /7 bytes as forwarded/);
  } finally {
    useAdvertisedLimits(undefined, undefined);
  }
});

test("a stream cap raised over 2 GiB is the upload cap: an upload is many messages", () => {
  useAdvertisedLimits(undefined, undefined);
  // A server started with --max-stream-bytes 8 GiB: the page builds
  // uploads up to that, where it stopped at the 2 GiB default before.
  const GIB = 1024 * 1024 * 1024;
  useAdvertisedLimits(undefined, BigInt(8 * GIB));
  assert.deepEqual(current(), { frameBytes: MAX_FRAME_BYTES, uploadBytes: 8 * GIB });
  // One byte over 2 GiB is a cap like any other.
  useAdvertisedLimits(undefined, BigInt(MAX_UPLOAD_BYTES) + 1n);
  assert.equal(current().uploadBytes, MAX_UPLOAD_BYTES + 1);
  // A cap past the largest size a Blob can report is that size.
  useAdvertisedLimits(undefined, 2n ** 53n);
  assert.equal(current().uploadBytes, Number.MAX_SAFE_INTEGER);
  useAdvertisedLimits(undefined, 2n ** 64n - 1n);
  assert.equal(current().uploadBytes, Number.MAX_SAFE_INTEGER);
  useAdvertisedLimits(undefined, undefined);
});

test("the 2 GiB ceiling bounds one message, and malformed values keep the defaults", () => {
  useAdvertisedLimits(undefined, undefined);
  // Exactly the ceiling is a usable advertised message limit.
  useAdvertisedLimits(BigInt(MAX_UPLOAD_BYTES), BigInt(MAX_UPLOAD_BYTES));
  assert.deepEqual(current(), { frameBytes: MAX_UPLOAD_BYTES - 16, uploadBytes: MAX_UPLOAD_BYTES });
  // One byte over is not: no protobuf message is that long, so the frame
  // limit falls back to its standalone default. The upload cap beside it
  // is no message and is taken as advertised.
  useAdvertisedLimits(BigInt(MAX_UPLOAD_BYTES) + 1n, BigInt(MAX_UPLOAD_BYTES) + 1n);
  assert.deepEqual(current(), { frameBytes: MAX_FRAME_BYTES, uploadBytes: MAX_UPLOAD_BYTES + 1 });
  useAdvertisedLimits(2n ** 63n, undefined);
  assert.deepEqual(current(), { frameBytes: MAX_FRAME_BYTES, uploadBytes: MAX_UPLOAD_BYTES });
  // Values that are not positive byte counts fall back on both sides,
  // including ones protobuf could not even carry.
  useAdvertisedLimits(0n, -1n);
  assert.deepEqual(current(), { frameBytes: MAX_FRAME_BYTES, uploadBytes: MAX_UPLOAD_BYTES });
  useAdvertisedLimits(0n, 0n);
  assert.deepEqual(current(), { frameBytes: MAX_FRAME_BYTES, uploadBytes: MAX_UPLOAD_BYTES });
  useAdvertisedLimits(NaN, 1.5);
  assert.deepEqual(current(), { frameBytes: MAX_FRAME_BYTES, uploadBytes: MAX_UPLOAD_BYTES });
  useAdvertisedLimits(-5, Number.MAX_SAFE_INTEGER + 2);
  assert.deepEqual(current(), { frameBytes: MAX_FRAME_BYTES, uploadBytes: MAX_UPLOAD_BYTES });
  useAdvertisedLimits(undefined, undefined);
  assert.deepEqual(current(), { frameBytes: MAX_FRAME_BYTES, uploadBytes: MAX_UPLOAD_BYTES });
});

test("learn: the header, then typed and file documents", async () => {
  const long = "word ".repeat(40);
  const f = await frames(learnBody({ minTermFrequency: 2, lowercase: true }, ["typed text", file("from a file \u00e9"), file(long)]));
  assert.equal(f.length, 4);
  const h = fromBinary(LearnVocabularyHeaderSchema, f[0]);
  assert.equal(h.minTermFrequency, 2);
  assert.equal(h.lowercase, true);
  assert.deepEqual(f.slice(1).map((x) => fromBinary(LearnVocabularyDocumentSchema, x).text), ["typed text", "from a file \u00e9", long]);
});

test("index: one request per document, the file as its text", async () => {
  const f = await frames(indexBody("idx", [{ id: "a", text: "typed" }, { id: "b.txt", text: file("x".repeat(200)) }]));
  const docs = f.map((x) => fromBinary(IndexDocumentRequestSchema, x));
  assert.deepEqual(docs.map((d) => [d.indexName, d.docId, d.text]), [["idx", "a", "typed"], ["idx", "b.txt", "x".repeat(200)]]);
});

test("import: the header frame, then the raw file", async () => {
  const raw = "word\tcount\nhello\t3\n";
  const all = new Uint8Array(await importBody({ formatId: "tsv", name: "d", byteSize: 19n, sha256: "ab" }, file(raw)).arrayBuffer());
  const n = new DataView(all.buffer, 1, 4).getUint32(0, false);
  const h = fromBinary(ImportDictionaryHeaderSchema, all.subarray(5, 5 + n));
  assert.equal(h.formatId, "tsv");
  assert.equal(h.byteSize, 19n);
  assert.equal(new TextDecoder().decode(all.subarray(5 + n)), raw);
});
