// The calls behind `run recall` and `run quantize`, against a made-up
// server: the sentences and the ranges they start from, the request with
// its three outputs, a model that is busy, and what each block refuses
// before it sends anything.

import { test } from "node:test";
import assert from "node:assert/strict";
import { Code, ConnectError } from "@connectrpc/connect";
import type { ModelInferRequest, ModelInferResponse } from "../src/gen/open_inference_grpc_pb.js";
import { batches, bookOff, bookPicks, calibrationOf, floatsOf, formsOf, formsRequest, infer, known, MOST_TEXTS, sentencesOf, textsPerCall, TRIES } from "../src/learn/book.js";
import type { Context, Pick } from "../src/learn/contract.js";
import { askedOf, MOST_QUERIES, recall } from "../src/learn/runs/recall.js";
import { quantize, textOf } from "../src/learn/runs/quantize.js";
import { loadSample, samples } from "../src/learn/sampletexts.js";
import { rangesOf, rangeTable } from "../src/viz/codes.js";
import { answerTo, binaryRow, DIM, int8Row, server, settings, textsOf, vectorOf } from "./bookfixture.js";

const LONG = Array.from({ length: 1348 }, (_, i) => `Sentence ${i}, about tea.`);
const BOOKS: Record<string, string> = {
  "catalog.json": '[{"title":"A Company","file":"company.txt"},{"title":"A Book","file":"book.txt"},{"title":"A Long Book","file":"long.txt"}]',
  "texts/company.txt": "Steve Jobs founded Apple.",
  "texts/book.txt": "The first\nline is broken.\n\nThe second is not.\n\nThe third is the last.",
  "texts/long.txt": LONG.join("\n\n"),
  "texts/empty.txt": " \n\n ",
};
samples.load = async (path: string) => {
  if (!(path in BOOKS)) throw new Error("Could not load sample data (HTTP 404).");
  return new Response(BOOKS[path]);
};
const BOOK = ["The first line is broken.", "The second is not.", "The third is the last."];

/** Runs `work` with every pause cut to nothing, and gives the pauses it asked for. */
async function paused(work: () => Promise<unknown>): Promise<number[]> {
  const [real, asked] = [globalThis.setTimeout, [] as number[]];
  globalThis.setTimeout = ((f: () => void, ms: number) => {
    asked.push(ms);
    return real(f, 0);
  }) as typeof setTimeout;
  try {
    await work();
  } finally {
    globalThis.setTimeout = real;
  }
  return asked;
}
const BUSY = "TURBO_E_BUSY: all 2 sessions of the model are held";

test("before the catalog is loaded there is no book, and the blocks say so", () => {
  const { ctx } = server(["small", "large"]);
  const off = (values: Record<string, string[]>, at: Context = ctx) => bookOff(settings(values), at);
  assert.equal(off({}), "This page has no sample texts to search: they come with the workbench.");
  assert.equal(off({ model: ["huge"] }), "The server does not serve the embedding model huge. Load it in the workbench's Models tab.");
  assert.equal(off({}, server([]).ctx), "No embedding model is loaded. Install and load one in the workbench's Models tab.");
  assert.equal(off({}, { served: null } as unknown as Context), "", "a server that did not answer is told of by the page itself");
});

test("a book is split once, into sentences on one line each", async () => {
  await loadSample("book.txt");
  await loadSample("empty.txt");
  const { ctx, split } = server();
  assert.equal(bookOff(settings({ model: ["small"] }), ctx), "");
  assert.equal(known("book.txt", "small", 2).sentences, undefined);
  assert.deepEqual(await sentencesOf("book.txt", ctx), BOOK);
  assert.deepEqual(await sentencesOf("book.txt", ctx), BOOK);
  assert.deepEqual(split, [BOOKS["texts/book.txt"]], "one call, with the text as it is");
  assert.deepEqual(known("book.txt", "small", 2).sentences, BOOK);
  await assert.rejects(sentencesOf("empty.txt", ctx), /^Error: the text has no sentence to search$/);
});

test("the ranges come from sentences spaced evenly through the book, and are asked for once for each model and size", async () => {
  await loadSample("long.txt");
  const { ctx, inferred } = server();
  const two = await calibrationOf("long.txt", "small", 2, ctx);
  assert.deepEqual(two.at, [0, 674]);
  assert.deepEqual(two.ranges, rangesOf([vectorOf(LONG[0]), vectorOf(LONG[674])]));
  assert.equal(await calibrationOf("long.txt", "small", 2, ctx), two, "the second time it is already there");
  assert.equal(inferred.length, 1);
  assert.deepEqual([textsOf(inferred[0]), inferred[0].outputs.length], [[LONG[0], LONG[674]], 0], "the server's own output is the float32 vectors");
  const all = await calibrationOf("long.txt", "small", 5000, ctx);
  assert.equal(all.at.length, LONG.length, "no more sentences than the book has");
  assert.deepEqual(inferred.slice(1).map((r) => textsOf(r).length), [1000, 348], "a call has at most 1,000 texts");
  await calibrationOf("long.txt", "large", 2, ctx);
  assert.equal(inferred.length, 4, "another model has vectors of its own");
});

test("one request names the three outputs, and has the ranges when they are known", () => {
  const ranges = rangesOf([vectorOf("a"), vectorOf("b")]);
  const request = formsRequest("small", ["a", "b"], ranges);
  assert.deepEqual([request.modelName, request.outputs.map((o) => o.name)], ["small", ["vectors", "vectors_int8", "vectors_ubinary"]]);
  assert.deepEqual(request.inputs.map((i) => [i.name, i.datatype, i.shape]), [["texts", "BYTES", [2n]], ["int8_ranges", "FP32", [2n, BigInt(DIM)]]]);
  assert.deepEqual([...request.inputs[1].contents!.fp32Contents], rangeTable(ranges));
  assert.deepEqual(formsRequest("small", ["a"]).inputs.map((i) => i.name), ["texts"]);
  const forms = formsOf(answerTo(request), 2);
  assert.deepEqual(forms, { float32: ["a", "b"].map(vectorOf), int8: ["a", "b"].map((t) => int8Row(vectorOf(t), ranges)), binary: ["a", "b"].map((t) => binaryRow(vectorOf(t))) });
});

test("an answer that is not what was asked for is refused by the name of its output", () => {
  const request = formsRequest("small", ["a", "b"], rangesOf([vectorOf("a"), vectorOf("b")]));
  const broken = (change: (a: ReturnType<typeof answerTo>) => void) => () => {
    const answer = answerTo(request);
    change(answer);
    return formsOf(answer, 2);
  };
  assert.throws(broken((a) => a.outputs.pop()), { message: "the answer has no output vectors_ubinary" });
  assert.throws(broken((a) => (a.outputs[1].datatype = "FP32")), { message: "the output vectors_int8 is FP32, and this page reads INT8" });
  assert.throws(broken((a) => (a.rawOutputContents[2] = new Uint8Array(3))), { message: "the output vectors_ubinary is not 2 rows of 2" });
  assert.throws(() => floatsOf(answerTo(request), 3), { message: "the output vectors is not 3 rows of 12" });
});

test("texts go in groups of the size a call may have, in their order", () => {
  assert.deepEqual(batches(LONG, MOST_TEXTS).map((b) => b.length), [1000, 348]);
  assert.deepEqual(batches(LONG, 500).flat(), LONG);
  assert.deepEqual([batches([], 10), batches(["a"], 10)], [[], [["a"]]]);
});

test("a call has as many texts as the model takes, and never more than 1,000", async () => {
  for (const [takes, want] of [[64, 64], [1024, 1000], [0, 1000]]) {
    const { ctx, looked } = server(["small"], takes);
    const name = `takes ${takes}`;
    assert.deepEqual([await textsPerCall(name, ctx), await textsPerCall(name, ctx), looked], [want, want, [name]], "the model is asked for its limit once");
  }
  // A model of small batches: the calibration and the search are cut to its size, and nothing is refused.
  const { ctx, inferred } = server(["tight"], 500);
  const asks = settings({ sample: ["long.txt"], model: ["tight"], calibrate: ["1000"], query: ["a cat"] });
  await loadSample("long.txt");
  assert.equal(textsOf(recall.request(asks, ctx) as ModelInferRequest).length <= MOST_TEXTS, true);
  await recall.call(recall.request(asks, ctx), ctx);
  assert.deepEqual(inferred.map((r) => textsOf(r).length), [500, 500, 500, 500, 349]);
  assert.equal(textsOf(recall.request(asks, ctx) as ModelInferRequest).length, 500, "the page shows the call it sends");
});

test("while every session of the model is in use the page asks again, a little later each time", async () => {
  const { ctx, inferred } = server();
  const real = ctx.clients.inference.modelInfer;
  let refuse = 3;
  (ctx.clients.inference as { modelInfer: unknown }).modelInfer = async (request: ModelInferRequest) => {
    if (refuse-- > 0) throw new ConnectError(BUSY, Code.Unavailable);
    return real(request);
  };
  const pauses = await paused(() => infer(formsRequest("small", ["a"], rangesOf([vectorOf("a")])), ctx));
  assert.deepEqual([pauses, inferred.length], [[60, 120, 180], 1]);
  refuse = Infinity;
  let asked = 0;
  const pausesOfAll = await paused(() => assert.rejects(infer(formsRequest("small", ["a"]), ctx).finally(() => asked++), /TURBO_E_BUSY/));
  assert.deepEqual([pausesOfAll.length, asked], [TRIES - 1, 1], "after eight times the reader sees the refusal");
});

test("a round trip is the answered call's alone, without the refused ones and the pauses", async () => {
  const { ctx } = server();
  const real = ctx.clients.inference.modelInfer;
  let [now, refuse] = [0, 2];
  const clock = performance.now;
  // A clock that goes on by 7 in every call, whether it is refused or answered.
  performance.now = () => now;
  (ctx.clients.inference as { modelInfer: unknown }).modelInfer = async (request: ModelInferRequest) => {
    now += 7;
    if (refuse-- > 0) throw new ConnectError(BUSY, Code.Unavailable);
    return real(request);
  };
  ctx.inference = { attempts: 0, completed: 0, retries: 0 };
  const took: number[] = [];
  try {
    await paused(() => infer(formsRequest("small", ["a"], rangesOf([vectorOf("a")])), ctx, (ms) => took.push(ms)));
  } finally {
    performance.now = clock;
  }
  assert.deepEqual([took, now], [[7], 21]);
  assert.deepEqual(ctx.inference, { attempts: 3, completed: 1, retries: 2 });
});

test("any other refusal is shown at once, and so is a busy model once the reader has pressed Stop", async () => {
  const { ctx, stop } = server();
  const refuse = (e: ConnectError) => ((ctx.clients.inference as { modelInfer: unknown }).modelInfer = async () => Promise.reject(e));
  const ask = () => infer(formsRequest("small", ["a"]), ctx);
  for (const [message, code] of [["the server is gone", Code.Unavailable], [BUSY, Code.Internal], ["no such model", Code.NotFound]] as const) {
    refuse(new ConnectError(message, code));
    assert.deepEqual(await paused(() => assert.rejects(ask(), new RegExp(message))), []);
  }
  refuse(new ConnectError(BUSY, Code.Unavailable));
  stop.abort();
  ctx.inference = { attempts: 0, completed: 0, retries: 0 };
  assert.deepEqual(await paused(() => assert.rejects(ask(), /AbortError/)), []);
  assert.equal(ctx.inference.attempts, 0);
});

const values = (p: Pick): string[] => (p.kind === "choice" ? p.options.map((o) => o.value) : []);

test("the choices are the book, the model when the block names none, and the calibration, the block's own chosen", () => {
  const { ctx } = server(["small", "large"]);
  const picks = bookPicks(settings({ sample: ["book.txt"], calibrate: ["10"] }), ctx);
  assert.deepEqual(picks.map((p) => p.label), ["Text", "Model", "Calibrate int8 on"]);
  assert.deepEqual(picks.map(values), [["book.txt", "company.txt", "long.txt"], ["small", "large"], ["2", "10", "100", "1000"]]);
  const now = (p: Pick): string | undefined => (p.kind === "choice" ? p.now : undefined);
  assert.equal(now(picks[2]), "10");
  assert.equal(now(bookPicks(settings({ model: ["small"] }), ctx)[1]), "100", "without the setting, 100 sentences");
  assert.deepEqual(bookPicks(settings({ model: ["small"] }), ctx).map(values), [["company.txt", "book.txt", "long.txt"], ["2", "10", "100", "1000"]]);
  assert.deepEqual(recall.picks(settings({ model: ["small"], query: ["a", "b"] }), ctx).at(-1), { kind: "lines", key: "query", label: "The queries, one per line", values: ["a", "b"] });
  assert.deepEqual(quantize.picks(settings({ model: ["small"], text: ["a cat"] }), ctx).at(-1), { kind: "line", key: "text", label: "The query", value: "a cat" });
});

test("run recall sends its queries and the whole book, in as few calls as the server takes", async () => {
  const { ctx, split, inferred } = server();
  const asks = settings({ sample: ["long.txt"], model: ["third"], calibrate: ["10"], query: ["a  cat", "the tarts"] });
  await recall.ready?.(asks, ctx);
  const ask = () => recall.request(asks, ctx) as ModelInferRequest;
  const request = ask();
  assert.deepEqual([request.modelName, request.inputs.map((i) => i.name)], ["third", ["texts"]], "there are no ranges yet");
  const answer = (await recall.call(request, ctx)) as ModelInferResponse;
  assert.equal(split.length, 0, "an earlier run has split this book");
  assert.deepEqual(inferred.map((r) => textsOf(r).length), [10, 1000, 350], "the calibration, then two queries and 1,348 sentences");
  assert.deepEqual(textsOf(inferred[1]).slice(0, 3), ["a cat", "the tarts", LONG[0]]);
  assert.equal(textsOf(inferred[2]).at(-1), LONG.at(-1));
  assert.deepEqual(answer.outputs[0].shape, [1000n, BigInt(DIM)]);
  assert.deepEqual(request.inputs, inferred[1].inputs, "the call the page shows is the first one of the search");
  // The second time the page knows the whole request before it is sent.
  assert.deepEqual(ask().inputs, request.inputs);
});

test("run quantize sends one text, with the ranges of the book's sentences", async () => {
  const { ctx, inferred } = server();
  const asks = settings({ sample: ["book.txt"], model: ["small"], calibrate: ["2"], text: [" a cat that\u00a0can disappear "] });
  await quantize.ready?.(asks, ctx);
  const request = quantize.request(asks, ctx) as ModelInferRequest;
  await quantize.call(request, ctx);
  assert.deepEqual(inferred.map(textsOf), [[BOOK[0], BOOK[1]], ["a cat that can disappear"]]);
  const ranges = rangesOf([vectorOf(BOOK[0]), vectorOf(BOOK[1])]);
  assert.deepEqual([...inferred[1].inputs[1].contents!.fp32Contents], rangeTable(ranges));
  assert.deepEqual(request.inputs, inferred[1].inputs);
});

test("each block refuses what it cannot run, and says what to change", () => {
  const ask = (values: Record<string, string[]>) => () => askedOf(settings({ sample: ["book.txt"], query: ["a"], ...values }));
  assert.throws(ask({ query: [] }), { message: "there is no query: write one or more in the box" });
  assert.throws(ask({ query: Array.from({ length: MOST_QUERIES + 1 }, (_, i) => `q${i}`) }), { message: "there are 21 queries, and a run takes at most 20" });
  assert.throws(ask({ calibrate: ["0"] }), { message: "calibrate is 0, and it must be a whole number of at least 1" });
  assert.throws(ask({ candidates: ["many"] }), { message: "candidates is many, and it must be a whole number of at least 1" });
  assert.deepEqual(ask({})(), { file: "book.txt", calibrate: 100, candidates: 40, queries: ["a"] });
  assert.throws(() => textOf(settings({ text: ["  "] })), { message: "there is no text: write one in the box" });
  assert.deepEqual(textOf(settings({ sample: ["book.txt"], calibrate: ["10"], text: ["a\tcat"] })), { file: "book.txt", calibrate: 10, text: "a cat" });
});
