// A live block's settings, the request a run block makes of them, and
// what "Show the call" lists: read from the generated descriptors, never
// a hand-written copy of the proto.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { Code, ConnectError } from "@connectrpc/connect";
import { ModelInferRequestSchema, ModelInferResponseSchema, type ModelInferRequest } from "../src/gen/open_inference_grpc_pb.js";
import { CapabilitiesResponseSchema, DeviceBackend } from "../src/gen/turbo_analysis_pb.js";
import { fieldRows, textOf, typeOf } from "../src/learn/call.js";
import { commandOf, each, linesOf, path, settingsOf, textLines, type Context, type Recipe } from "../src/learn/contract.js";
import { counted, reading, shade } from "../src/learn/figures/similarity.js";
import { RUNS } from "../src/learn/registry.js";
import { drawn, failure, LEAD_LINES, methodOf, once, reach, rows, shown, tripLine } from "../src/learn/run.js";
import { matched } from "../src/learn/runs/embed.js";
import { unescaped } from "../src/learn/viewdoc.js";
import { cosine, vectorsOf } from "../src/vectors.js";

const attributes = [
  { name: "class", value: "turbo-block" },
  { name: "data-turbo-kind", value: "run" },
  { name: "data-turbo-name", value: "embed" },
  { name: "data-set-text", value: "The cat sat on the mat.\nA kitten rested on the rug." },
  { name: "data-set-caption", value: "Two sentences." },
];

const served = create(CapabilitiesResponseSchema, {
  bundles: [
    { name: "potion-base-8M", task: "TASK_EMBED", execution: { backend: DeviceBackend.CPU, deviceName: "Xeon" } },
    { name: "bge-reranker", task: "TASK_RERANK" },
    { name: "minilm", task: "TASK_EMBED" },
  ],
});

function context(over: Partial<Context> = {}): Context {
  return { clients: {} as Context["clients"], served, forwarded: null, signal: new AbortController().signal, source: { kind: "live" }, ...over };
}

test("settings are the data-set attributes, a repeated one split by line", () => {
  const s = settingsOf(attributes);
  assert.deepEqual(s.all("text"), ["The cat sat on the mat.", "A kitten rested on the rug."]);
  assert.equal(s.one("text"), "The cat sat on the mat.");
  assert.equal(s.one("caption"), "Two sentences.");
  assert.equal(s.one("model"), undefined);
  assert.deepEqual(s.all("model"), []);
  // Other attributes of the element are not settings.
  assert.equal(s.one("turbo-name"), undefined);
  assert.equal(s.one("class"), undefined);
});

test("the reader's choice stands in for a setting", () => {
  const s = settingsOf(attributes, { model: ["minilm"] });
  assert.equal(s.one("model"), "minilm");
  assert.deepEqual(s.all("text").length, 2);
  // And the reader's own lines for the lesson's.
  assert.deepEqual(settingsOf(attributes, { text: linesOf("  one \n\n two\n") }).all("text"), ["one", "two"]);
  assert.deepEqual(linesOf(" \n"), []);
});

test("a box that is one text keeps the spaces at the ends of its lines, and a blank line as the escape of its line break", () => {
  assert.deepEqual(textLines("one\u00a0 \n two"), ["one\u00a0 ", " two"]);
  assert.deepEqual(textLines("one\n\n  \ntwo\n"), ["one\\u{A}\\u{A}  ", "two\\u{A}"]);
  assert.deepEqual(textLines("\n\none"), ["\\u{A}\\u{A}one"]);
  // An example takes no blank setting, and what it is given makes the text of the box again.
  for (const box of ["one", "one\n\ntwo", "\n one \n\n\n two\n\n", "a\\u{AD}b\n"]) {
    const lines = textLines(box);
    assert.ok(lines.every((l) => l.trim() !== ""), lines.join("|"));
    assert.equal(unescaped(lines.join("\n")), unescaped(box));
  }
  assert.deepEqual(textLines(" \n\n"), []);
});

test("the example's command gives each setting, quoted for a shell, as turbo-manual writes it", () => {
  // The same block and the same line as turbo-manual's own test
  // (a_run_block_shows_its_program_and_the_command_that_runs_it).
  const block = [{ name: "data-turbo-name", value: "embed" }, { name: "data-set-text", value: "The cat's mat.\na <b> & \"c\"" }];
  assert.equal(commandOf("embed", block), "cargo run -p turbo-manual-examples --example embed -- --text 'The cat'\\''s mat.' --text 'a <b> & \"c\"'");
  // What the reader sets is what the command sends.
  assert.equal(commandOf("embed", block, { text: ["mine"], model: ["minilm"] }), "cargo run -p turbo-manual-examples --example embed -- --text 'mine' --model 'minilm'");
});

test("run embed sends each text as one row of the texts tensor to the model the reader chose", () => {
  const embed = RUNS.embed;
  assert.equal(methodOf(embed), "inference.GRPCInferenceService/ModelInfer");
  assert.throws(() => embed.request(settingsOf(attributes), context()), /^Error: Choose a model\.$/);
  const request = embed.request(settingsOf(attributes, { model: ["potion-base-8M"] }), context()) as ModelInferRequest;
  assert.equal(request.modelName, "potion-base-8M");
  assert.equal(request.inputs.length, 1);
  const input = request.inputs[0];
  assert.deepEqual([input.name, input.datatype, input.shape], ["texts", "BYTES", [2n]]);
  const decoder = new TextDecoder();
  assert.deepEqual(input.contents?.bytesContents.map((b) => decoder.decode(b)), ["The cat sat on the mat.", "A kitten rested on the rug."]);
});

test("run embed takes the model the lesson names, or the reader's pick", () => {
  const embed = RUNS.embed;
  const named = settingsOf([...attributes, { name: "data-set-model", value: "minilm" }]);
  assert.equal((embed.request(named, context()) as ModelInferRequest).modelName, "minilm");
  const texts = { kind: "lines", key: "text", label: "Texts, one per line", values: ["The cat sat on the mat.", "A kitten rested on the rug."] };
  assert.deepEqual(embed.picks(named, context()), [texts]);
  const picks = embed.picks(settingsOf(attributes), context());
  assert.deepEqual(picks, [
    {
      kind: "choice",
      key: "model",
      label: "Model",
      ask: "choose a model",
      options: [
        { value: "potion-base-8M", label: "potion-base-8M on CPU, Xeon" },
        { value: "minilm", label: "minilm" },
      ],
    },
    texts,
  ]);
  const own = embed.request(settingsOf(attributes, { model: ["minilm"], text: ["mine"] }), context()) as ModelInferRequest;
  assert.equal(own.modelName, "minilm");
  assert.deepEqual([own.inputs[0].shape, own.inputs[0].contents?.bytesContents.length], [[1n], 1]);
});

test("run embed is off with the reason when the server cannot run it", () => {
  const embed = RUNS.embed;
  assert.equal(embed.off(settingsOf(attributes), context()), "");
  const none = create(CapabilitiesResponseSchema, { bundles: [{ name: "bge-reranker", task: "TASK_RERANK" }] });
  assert.match(embed.off(settingsOf(attributes), context({ served: none })), /^No embedding model is loaded\./);
  const named = settingsOf([...attributes, { name: "data-set-model", value: "e5" }]);
  assert.match(embed.off(named, context()), /does not serve the embedding model e5/);
  // A reranker is not an embedding model, whatever the lesson calls it.
  const wrong = settingsOf([...attributes, { name: "data-set-model", value: "bge-reranker" }]);
  assert.match(embed.off(wrong, context()), /does not serve the embedding model bge-reranker/);
  // With no answer from the server the lesson's needs carry the reason.
  assert.equal(embed.off(settingsOf(attributes), context({ served: null })), "");
});

test("a field's type reads as the proto writes it", () => {
  const types = Object.fromEntries(ModelInferRequestSchema.fields.map((f) => [f.name, typeOf(f)]));
  assert.equal(types.model_name, "string");
  assert.equal(types.inputs, "repeated InferInputTensor");
  assert.equal(types.parameters, "map<string, InferParameter>");
  assert.equal(types.raw_input_contents, "repeated bytes");
});

test("show the call lists every field of the request with what this block sets", () => {
  const request = RUNS.embed.request(settingsOf(attributes, { model: ["potion-base-8M"] }), context());
  const rows = fieldRows(ModelInferRequestSchema, request);
  assert.deepEqual(rows.map((r) => r[0]), ModelInferRequestSchema.fields.map((f) => f.name));
  const by = Object.fromEntries(rows.map((r) => [r[0], r[2]]));
  assert.equal(by.model_name, '"potion-base-8M"');
  assert.equal(by.model_version, "not set");
  assert.equal(by.parameters, "not set");
  // Text sent as bytes reads as the text, with the proto's field names all the way down.
  assert.equal(by.inputs, '[{name: "texts", datatype: "BYTES", shape: [2], contents: {bytes_contents: ["The cat sat on the mat.", "A kitten rested on the rug."]}}]');
  // The proto's own names, as a reader will write them in another language.
  assert.ok(rows.every((r) => !/[A-Z]/.test(r[0])), "field names are the proto's, not the generated code's");
});

test("a value reads as the text format writes it", () => {
  const request = create(ModelInferRequestSchema, {
    modelName: "m",
    parameters: { truncate: { parameterChoice: { case: "stringParam", value: "END" } }, flag: { parameterChoice: { case: "boolParam", value: false } } },
    inputs: [{ name: "t", shape: [1n, 2n, 3n, 4n, 5n], contents: { bytesContents: [new Uint8Array([0, 159, 146, 150]), new TextEncoder().encode("caf\u00e9")] } }],
    rawInputContents: [new Uint8Array(8)],
  });
  const by = Object.fromEntries(fieldRows(ModelInferRequestSchema, request).map((r) => [r[0], r[2]]));
  // A map by its keys, a oneof by the member chosen, even at its default.
  assert.equal(by.parameters, '{truncate: {string_param: "END"}, flag: {bool_param: false}}');
  // A long list is cut and says how long it is; bytes that are no text by their length.
  assert.equal(by.inputs, '[{name: "t", shape: [1, 2, 3, 4, \u2026 5 in all], contents: {bytes_contents: [4 bytes, "caf\u00e9"]}}]');
  assert.equal(by.raw_input_contents, "[8 bytes]");
  assert.equal(textOf(ModelInferRequestSchema, request as unknown as Record<string, unknown>).startsWith('model_name: "m", parameters: {'), true);
});

test("a method's path is the one the bridge and the server use", () => {
  assert.equal(path(RUNS.embed.method), "/inference.GRPCInferenceService/ModelInfer");
});

test("a matrix cell reads as a sentence", () => {
  assert.equal(reading(0, 1, 0.71234), "Text 1 and text 2: cosine 0.712");
  assert.equal(reading(2, 2, 1), "Text 3 with itself: 1.000");
});

test("the answer is counted in words that fit one vector as well as several", () => {
  assert.equal(counted(2, 256), "2 vectors of 256 numbers each.");
  assert.equal(counted(1, 256), "1 vector of 256 numbers.");
  assert.equal(counted(0, 0), "0 vectors of 0 numbers each.");
});

test("a cell is shaded by the cosine itself, so an unrelated pair stays pale", () => {
  // Measured on potion-base-8M: an unrelated pair, the lesson's pair, a text with itself.
  const [apart, alike, same] = [shade(-0.033), shade(0.4), shade(1)];
  assert.equal(apart, shade(0), "nothing below 0 is darker than 0");
  assert.ok(apart < 0.1 && alike > 0.3 && alike < 0.5 && same > 0.8, `${apart} ${alike} ${same}`);
  assert.equal(shade(1.2), same);
});

test("the round trip is reported as measured in the browser", () => {
  assert.equal(tripLine(1234), "Answered in 1.2 s, measured in this browser: the round trip through the workbench.");
  assert.equal(tripLine(354, 42), "42 calls took 354 ms, measured in this browser.");
  // A fast answer is not "0.0 s".
  assert.match(tripLine(41.6), /^Answered in 42 ms, /);
  assert.match(tripLine(0.2), /^Answered in 1 ms, /);
  assert.match(tripLine(999.4), /^Answered in 999 ms, /);
  assert.match(tripLine(999.6), /^Answered in 1\.0 s, /);
});

test("a failed call shows its gRPC status and the server's own message", () => {
  const failed = failure(new ConnectError("model e5 is not loaded", Code.NotFound));
  assert.equal(failed.status, "NOT_FOUND: model e5 is not loaded");
  assert.ok(failed.text.length > 0);
});

test("a recipe that cannot build its request is a run that failed, not a button that stops working", async () => {
  const recipe = { ...RUNS.embed, request: () => { throw new Error("no text to send"); } } as Recipe;
  // The throw is the run's own rejection, where the block's one catch
  // and its finally are: nothing escapes before them.
  let run: Promise<unknown> = Promise.resolve();
  let escaped = "";
  try {
    run = once(recipe, settingsOf([]), context(), "embed");
  } catch (e) {
    escaped = String(e);
  }
  assert.equal(escaped, "", "the throw left the run before its catch");
  await assert.rejects(run, /no text to send/);
  const failed = failure(new Error("no text to send"));
  assert.equal(failed.status, "", "nothing was sent, so there is no gRPC status");
  assert.equal(failed.text, "This block could not make its call, and nothing was sent: no text to send");
});

test("a recorded answer is decoded with no call made", async () => {
  const called: string[] = [];
  const recipe = { ...RUNS.embed, call: async () => { called.push("call"); throw new Error("called"); } } as Recipe;
  const source = { kind: "recorded" as const, bytes: async (name: string) => { called.push(name); return new Uint8Array(); } };
  const { request, reply } = await once(recipe, settingsOf([{ name: "data-set-text", value: "one" }, { name: "data-set-model", value: "m" }]), context({ source }), "embed");
  assert.deepEqual(called, ["embed"]);
  assert.equal((request as ModelInferRequest).modelName, "m");
  assert.equal(reply.$typeName, "inference.ModelInferResponse");
});

test("one block that cannot be set up does not take the later blocks with it", async () => {
  const up: string[] = [];
  const down: string[] = [];
  const bring = async (name: string): Promise<void> => {
    if (name === "b") throw new Error("its figure threw");
    if (name === "c") throw "a string";
    up.push(name);
  };
  await each(["a", "b", "c", "d"], bring, (name, why) => down.push(`${name}: ${why}`));
  assert.deepEqual(up, ["a", "d"]);
  assert.deepEqual(down, ["b: its figure threw", "c: a string"]);
});

test("the embed block hands its texts to the Embed tab, one per line as the tab takes them", () => {
  const to = RUNS.embed.tab?.(settingsOf(attributes, { text: ["mine", "and this"] }), context());
  assert.deepEqual(to, { tab: "embed", label: "Embed", fields: { "embed-texts": "mine\nand this" } });
});

test("text with Windows line endings reads as text in the call", () => {
  const request = create(ModelInferRequestSchema, { inputs: [{ name: "t", contents: { bytesContents: [new TextEncoder().encode("one\r\ntwo")] } }] });
  const by = Object.fromEntries(fieldRows(ModelInferRequestSchema, request).map((r) => [r[0], r[2]]));
  assert.equal(by.inputs, '[{name: "t", contents: {bytes_contents: ["one\r\ntwo"]}}]');
});

test("a cosine that is no number shades nothing", () => {
  assert.equal(shade(Number.NaN), shade(0));
  assert.equal(shade(Number.POSITIVE_INFINITY), shade(0));
});

test("an answer that cannot be drawn says the server answered", () => {
  assert.equal(drawn(() => {}), "");
  assert.equal(drawn(() => { throw new Error("FP64 is not read here"); }), "The server answered, but this block could not draw it: FP64 is not read here");
});

test("a cosine of a vector that is no number is no number, not a score", () => {
  assert.ok(Number.isNaN(cosine([Number.NaN, 0], [1, 0])));
  assert.ok(Number.isNaN(cosine([1, 0], [Number.NaN, 0])));
  // A vector of zeros still compares as 0, on the page and in the program.
  assert.equal(cosine([0, 0], [1, 0]), 0);
  // Against zeros it is 0, as in the lesson's Rust program.
  assert.equal(cosine([Number.NaN, 0], [0, 0]), 0);
  assert.equal(cosine([0, 0], [Number.NaN, 0]), 0);
  assert.equal(cosine([1, 0], [1, 0]), 1);
});

test("a request that cannot be made for the settings says why in the call panel", () => {
  assert.equal(shown(() => {}), "");
  assert.equal(shown(() => { throw new Error("no model is chosen"); }), "This block cannot show the call for these settings: no model is chosen");
});

test("run embed draws only an answer with one vector per text", () => {
  matched(["a", "b"], [[1], [2]]);
  assert.throws(() => matched(["a", "b"], [[1]]), /^Error: the answer holds 1 vector for 2 texts$/);
  assert.throws(() => matched(["a"], [[1], [2], [3]]), /^Error: the answer holds 3 vectors for 1 text$/);
});

test("only a matrix with one row per input is an embedding result", () => {
  const reply = (shape: bigint[], bytes = 16) => create(ModelInferResponseSchema, {
    outputs: [{ name: "vectors", datatype: "FP32", shape }],
    rawOutputContents: [new Uint8Array(bytes)],
  });
  assert.deepEqual(vectorsOf(reply([2n, 2n]), 2), [[0, 0], [0, 0]]);
  assert.throws(() => vectorsOf(reply([2n, 2n, 3n])), /matrix/);
  assert.throws(() => vectorsOf(reply([4n])), /matrix/);
  assert.throws(() => vectorsOf(reply([0n, 2n], 0)), /matrix/);
  assert.throws(() => vectorsOf(reply([2n, 0n], 0)), /matrix/);
  assert.throws(() => vectorsOf(reply([-2n, -2n])), /matrix/);
  assert.throws(() => vectorsOf(reply([2n, 2n]), 3), /Expected 3 rows, received 2/);
});

test("the page scrolls just far enough to show an answer, and never past its first line", () => {
  // In view already: the page stays.
  assert.equal(reach(100, 500, 800), 0);
  // Its end is below the screen and it fits: far enough to show its end, with room under it.
  assert.equal(reach(600, 900, 800), 116);
  // Taller than the screen: its first line stops just under the top.
  assert.equal(reach(600, 2400, 800), 584);
  // It starts above the screen or at its top: the reader scrolled there, and the page stays.
  assert.equal(reach(-40, 1200, 800), 0);
  assert.equal(reach(16, 1200, 800), 0);
});

test("a block as short as the first lesson's keeps Run under its boxes", () => {
  // Your first call compares two sentences; the centroids lesson's first block holds eighteen lines.
  assert.ok(LEAD_LINES >= 2 && LEAD_LINES < 18, String(LEAD_LINES));
});

test("a box's rows count a long line as the rows it wraps to", () => {
  assert.equal(rows([]), 0);
  assert.equal(rows(["", "short"]), 2);
  assert.equal(rows(["x".repeat(90)]), 1);
  assert.equal(rows(["x".repeat(91), "y"]), 3);
  // A query and seven sentences lead; five sentences do not; four paragraphs do.
  assert.ok(rows(Array.from({ length: 8 }, () => "A sentence.")) > LEAD_LINES);
  assert.ok(rows(Array.from({ length: 5 }, () => "A sentence.")) <= LEAD_LINES);
  assert.ok(rows(Array.from({ length: 4 }, () => "x".repeat(240))) > LEAD_LINES);
});
