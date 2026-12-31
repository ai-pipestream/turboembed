import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { RerankAndHighlightRequestSchema, RerankAndHighlightResponseSchema } from "../src/gen/turbo_rerank_highlight_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import { readings } from "../src/learn/runs/answers.js";

test("attach the answer to its input by index, count code points and keep abstention explicit", () => {
  const req = create(RerankAndHighlightRequestSchema, {
    candidates: [{ docId: "p1", text: "Mina" }, { docId: "p2", text: "🚲 came home." }],
  });
  const reply = create(RerankAndHighlightResponseSchema, {
    offsets: OffsetMode.CODE_POINT,
    results: [
      { inputIndex: 1, docId: "p2", calibratedProbability: 1, highlights: [{ spanStart: 7, spanEnd: 11, surface: "home" }] },
      { inputIndex: 0, docId: "p1", calibratedProbability: .92, qaAbstained: true },
    ],
  });
  const [a, b] = readings(req, reply);
  assert.deepEqual([a.id, a.input, a.span], ["p2", 1, { start: 7, end: 11 }]);
  assert.deepEqual([b.id, b.span, b.score], ["p1", null, .92]);
  const [top, next] = reply.results;
  next.qaAbstained = false;
  assert.throws(() => readings(req, reply));
  next.qaAbstained = true;
  top.highlights[0].spanEnd = 12;
  assert.throws(() => readings(req, reply));
  top.highlights[0].spanEnd = 11;
  reply.results[1] = top;
  assert.throws(() => readings(req, reply));
});
