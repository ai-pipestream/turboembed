// The calls behind `run blocks` and `run context`, against a made-up
// server: the page and the step that are sent, a page that comes back in
// several windows, the texts that are embedded, and what each block
// refuses before it sends anything.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { DocumentWindowResponseSchema, type AnalyzePipelineRequest, type DocumentWindowRequest, type DocumentWindowResponse } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode, TypedAnnotationSchema } from "../src/gen/turbo_typed_annotations_pb.js";
import { modelOff, modelPick } from "../src/learn/book.js";
import type { Context } from "../src/learn/contract.js";
import { clear, keep, missing } from "../src/learn/desk.js";
import { blockOf, blocks, pageText, STEP } from "../src/learn/runs/blocks.js";
import { context, docOf } from "../src/learn/runs/context.js";
import { samples } from "../src/learn/sampletexts.js";
import { pageOf } from "../src/viz/blocktree.js";
import { inContext, passagesOf } from "../src/viz/context.js";
import { server, settings, textsOf } from "./bookfixture.js";
import { PAGE, stretches, TEXT } from "./pagefixture.js";

samples.load = async (path: string) => {
  const files: Record<string, string> = { "catalog.json": '[{"title":"A summary","file":"around_the_world.md"}]', "texts/around_the_world.md": `${TEXT}\n` };
  if (!(path in files)) throw new Error("Could not load sample data (HTTP 404).");
  return new Response(files[path]);
};

const GRAPH = new Uint8Array([84, 71, 82, 70]);

/** A server that reads the page out of any graph, `size` bytes a window, and what it was asked. */
function windows(size: number, served = ["small"], takes = 1024, page = PAGE): ReturnType<typeof server> & { asked: DocumentWindowRequest[] } {
  const made = server(served, takes);
  const asked: DocumentWindowRequest[] = [];
  const total = page.bytes.length;
  const cuts = Array.from({ length: Math.ceil(total / size) - 1 }, (_, i) => (i + 1) * size);
  const all = stretches(page, cuts);
  const analysis = {
    async inspectDocumentWindow(request: DocumentWindowRequest) {
      asked.push(request);
      const [start, end] = [request.page * size, Math.min(total, (request.page + 1) * size)];
      const segments = all.filter((s) => start <= s.start && s.end <= end).map((s) => ({ start: s.start, end: s.end, annotations: s.around.map((a) => ({ layer: "turbo:structure", ...a })) }));
      return create(DocumentWindowResponseSchema, { window: { start, end, page: request.page, pageCount: cuts.length + 1, text: new TextDecoder().decode(page.bytes.slice(start, end)) }, segments });
    },
  };
  (made.ctx.clients as unknown as { analysis: unknown }).analysis = analysis;
  return { ...made, asked };
}

test("run blocks sends the sample page to the structure step, without the line break at its end", async () => {
  const s = settings({ sample: ["around_the_world.md"], save: ["fogg.graph"] });
  await blocks.ready?.(s, {} as Context);
  const request = blocks.request(s, {} as Context) as AnalyzePipelineRequest;
  assert.deepEqual([request.docId, request.text, request.steps, request.typedResult?.view, request.typedResult?.offsets], ["lesson", TEXT, [STEP], 0, OffsetMode.UTF8]);
  assert.equal(blocks.off(s, {} as Context), "", "the step needs no model");
  assert.equal(blocks.method.name, "AnalyzeDocumentProgressive");
});

test("the box has the page line by line, and a run sends the lines the reader leaves in it", async () => {
  const s = settings({ sample: ["around_the_world.md"] });
  const [box] = blocks.picks!(s, {} as Context);
  if (box.kind !== "lines") throw new Error("the page is in a box of lines");
  assert.deepEqual([box.key, box.whole, box.values.join("\n")], ["text", true, TEXT]);
  assert.equal(pageText(settings({ sample: ["around_the_world.md"], text: ["# Bag\\u{A}", "- two shirts\\u{A}"] })), "# Bag\n\n- two shirts");
});

test("a block of the layer keeps its kind, its parent, its depth and its bytes", () => {
  const annotation = (value: object) => create(TypedAnnotationSchema, { spans: [{ start: 3, end: 9 }], value } as never);
  assert.deepEqual(blockOf(annotation({ case: "structure", value: { kind: "list_item", parentIndex: 4, depth: 2 } })), { kind: "list_item", parent: 4, depth: 2, start: 3, end: 9 });
  assert.equal(blockOf(annotation({ case: "structure", value: { kind: "section", depth: 1 } })).parent, undefined, "a block that is in no other has no parent, not block 0");
  assert.throws(() => blockOf(annotation({ case: "sentence", value: {} })), { message: "the structure layer has an annotation of another kind" });
});

const ASK = { graph: ["fogg.graph"], model: ["small"], query: [" What is in Fogg's carpet bag? "] };

test("run context reads the kept graph window by window and embeds every passage twice", async () => {
  clear();
  keep("fogg.graph", GRAPH);
  const made = windows(100);
  const request = context.request(settings(ASK), made.ctx) as DocumentWindowRequest;
  assert.deepEqual([[...request.graph], request.view, request.offsets, request.filterLayers, request.page], [[...GRAPH], 0, OffsetMode.UTF8, ["turbo:structure"], 0]);
  const answer = (await context.call(request, made.ctx)) as DocumentWindowResponse;
  assert.deepEqual(made.asked.map((r) => r.page), [0, 1, 2, 3, 4, 5, 6]);
  const passages = passagesOf(PAGE);
  const doc = docOf(answer);
  if (!doc) throw new Error("the answer has no passages");
  assert.deepEqual(doc.passages, passages);
  assert.equal(doc.query, "What is in Fogg's carpet bag?");
  // One call: the question, every passage by itself, then every passage in its context.
  assert.deepEqual(made.inferred.map(textsOf), [[doc.query, ...passages.map((p) => p.alone), ...passages.map(inContext)]]);
  assert.deepEqual([doc.alone, doc.within].map((r) => r.map((p) => p.place).sort((a, b) => a - b)), [passages, passages].map((all) => all.map((_, i) => i + 1)));
  assert.equal(context.method.name, "InspectDocumentWindow");
});

test("a model that takes few texts in a call is asked several times", async () => {
  clear();
  keep("fogg.graph", GRAPH);
  const made = windows(16000, ["slow"], 10);
  await context.call(context.request(settings({ ...ASK, model: ["slow"] }), made.ctx), made.ctx);
  assert.deepEqual(made.inferred.map((r) => textsOf(r).length), [10, 10, 9]);
  assert.equal(made.asked.length, 1);
});

test("a page with nothing to search is an answer too, and nothing is embedded for it", async () => {
  clear();
  keep("fogg.graph", GRAPH);
  const title = pageOf("# Tea", [
    { kind: "section", depth: 1, start: 0, end: 5 },
    { kind: "heading", parent: 0, depth: 1, start: 0, end: 5 },
  ]);
  const made = windows(16000, ["small"], 1024, title);
  const answer = (await context.call(context.request(settings(ASK), made.ctx), made.ctx)) as DocumentWindowResponse;
  assert.deepEqual(docOf(answer), { query: "What is in Fogg's carpet bag?", passages: [], alone: [], within: [] });
  assert.equal(made.inferred.length, 0);
});

test("run context refuses a run with no graph kept and one with no question", () => {
  clear();
  const { ctx } = windows(16000);
  assert.throws(() => context.request(settings(ASK), ctx), { message: missing("fogg.graph") });
  keep("fogg.graph", GRAPH);
  assert.throws(() => context.request(settings({ ...ASK, query: ["  "] }), ctx), { message: "there is no question: write one in the box" });
});

test("a block that embeds is off without its model, and offers the choice when it names none", () => {
  const { ctx } = server(["small", "large"]);
  assert.equal(modelOff(settings({ model: ["small"] }), ctx), "");
  assert.notEqual(modelOff(settings({ model: ["other"] }), ctx), "");
  assert.notEqual(modelOff(settings({}), server([]).ctx), "");
  assert.deepEqual(modelPick(settings({ model: ["small"] }), ctx), []);
  const [pick] = modelPick(settings({}), ctx);
  if (pick.kind !== "choice") throw new Error("the model is a choice");
  assert.deepEqual([pick.key, pick.options.map((o) => o.value)], ["model", ["small", "large"]]);
  assert.deepEqual(context.picks!(settings({ ...ASK, model: [] }), ctx).map((p) => p.key), ["model", "query"]);
});
