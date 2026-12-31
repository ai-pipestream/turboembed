// The lesson "The document graph" held to its numbers, section by
// section, on the real model it names (docs/manual.md, Writing rules): a
// stack of each test's own serves potion-base-8M from the folder
// TURBO_E2E_LESSON_BUNDLES names, and every number, table and sentence
// the lesson states about what the reader sees is read off the page (or
// off the server where the page does not show it, or off the blocks'
// Rust programs), and each is also found in the lesson's own text, so
// neither can change alone: when a number in the lesson stops being what
// the page shows, the test that holds it fails and says which. Without
// the folder these tests are skipped, as learn.test.ts skips its own.
// The graph's size is the machine's: its last layer names the processor
// that computed the vectors, so the size the lesson states holds where
// that name is as long as the lesson says, and anywhere else by the rule
// the lesson gives (`graphSize`), which these tests hold.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { test } from "node:test";
import { create, equals, fromBinary, toBinary } from "@bufbuild/protobuf";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalysisService, AnalyzePipelineRequestSchema, AnalyzeProgressiveEventSchema, DocumentGraphResponseSchema, type DocumentGraphResponse } from "../src/gen/turbo_analysis_pb.js";
import { walkGraph, type Part } from "../src/graphwire.js";
import { InspectDocumentGraphRequestSchema, OffsetMode, TypedDocumentResultSchema, TypedLayerSchema, type TypedDocumentResult } from "../src/gen/turbo_typed_annotations_pb.js";
import {
  answers,
  boxes,
  calls,
  downloaded,
  envelopes,
  htmlTable,
  lessonText,
  lineBoxes,
  message,
  narration,
  narrations,
  offered,
  open,
  openLesson,
  options,
  pointed,
  pointedRow,
  press,
  run,
  seek,
  shownCommand,
  status,
  type Find,
} from "./lesson-page.js";
import { Stack } from "./stack.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const BIN = process.env.TURBO_E2E_BIN ?? "";
/** Where the blocks' Rust programs are built: `examples/` under the runner's binaries, unless named apart. */
const EXAMPLES = process.env.TURBO_E2E_EXAMPLES ?? BIN;
/** The model the lesson's numbers are written for, and the only one served, so no Model menu appears. */
const MODEL = "potion-base-8M";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];
const PATH = "/learn/graph/document-graph";
const LESSON = lessonText(PATH);
const says = LESSON.says;
const METHOD = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";
const ROUNDTRIP = "turbo.result.v1.AnalysisService/RoundTripDocumentGraph";
const REFUSED_LOG = /^console: Failed to load resource: the server responded with a status of 400\b/;
const LINES = LESSON.runs[0].lines.get("text") ?? [];
const TEXT = LINES.join("\n\n");
const enc = new TextEncoder();
const dec = new TextDecoder();
const num = (s: string): number => Number(s.replaceAll(",", ""));
const grouped = (n: number): string => n.toLocaleString("en-US");
const strip = (s: string): string => s.replaceAll("`", "");

interface Blocks {
  graph: Locator;
  roundtrip: Locator;
  export: Locator;
}

/**
 * A real stack, a browser and the lesson open on it; closed after
 * `body`. The page records no error by the end, but for the line the
 * browser logs for each refused graph, which `refused` takes away.
 */
async function onLesson(body: (page: Page, blocks: Blocks, stack: Stack, errors: string[]) => Promise<void>): Promise<void> {
  const stack = await Stack.start({ models: MODELS });
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900, reducedMotion: "reduce" }, errors);
    const find: Find = await openLesson(page, stack.url, PATH, 3);
    await body(page, { graph: find("graph"), roundtrip: find("roundtrip"), export: find("export") }, stack, errors);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await stack.close();
  }
}

/** Runs `roundtrip`, which the server refuses: the browser logs exactly the line of a 400. */
async function refused(roundtrip: Locator, errors: string[]): Promise<void> {
  const before = errors.length;
  await press(roundtrip);
  for (let i = 0; i < 20 && errors.length === before; i++) await roundtrip.page().waitForTimeout(100);
  const fresh = errors.splice(before);
  assert.equal(fresh.length, 1, `one line logged for the refused graph: ${fresh.join(" | ")}`);
  assert.match(fresh[0], REFUSED_LOG);
}

/** Runs the first block and gives its final answer, as the page got it, and the file its Save button downloads. */
async function graphRun(page: Page, graph: Locator): Promise<{ complete: DocumentGraphResponse; file: Uint8Array }> {
  const got = answers(page, METHOD);
  await run(graph);
  const events = envelopes(await got[got.length - 1]).map((b) => fromBinary(AnalyzeProgressiveEventSchema, b));
  const complete = events.find((e) => e.event.case === "complete")?.event.value as DocumentGraphResponse | undefined;
  if (!complete) throw new Error("the stream has no complete event");
  return { complete, file: (await downloaded(graph.locator("button.sc-save"))).bytes };
}

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const layersTable = (graph: Locator): Locator => graph.locator("table.sc-layers");
const itemsTable = (graph: Locator): Locator => graph.locator("table.sc-items");
const marks = (graph: Locator, k: number): Locator => graph.locator(`.sc-track[data-lane="${k}"] .sc-mark`);
const lanes = (graph: Locator): Locator => graph.locator(".sc-lanes > .sc-row.sc-lane");
const laneButtons = (graph: Locator): Locator => graph.locator(".sc-label button.sc-name");
const readings = (graph: Locator, k: number): Promise<string[]> => marks(graph, k).evaluateAll((ms) => ms.map((m) => m.getAttribute("aria-label") ?? ""));
const partsTable = (roundtrip: Locator): Locator => roundtrip.locator("table.tp-table");
const partRow = (rows: string[][], name: string): string[] => rows.find((r) => r[0] === name) ?? [];
const change = (roundtrip: Locator): Locator => lineBoxes(roundtrip).nth(0);
const formatNote = async (exp: Locator): Promise<string> => (await exp.locator(".turbo-answer .fc-note").textContent()) ?? "";
/** The lanes by layer, in the graph's order. */
const LANE = { structure: 0, sentences: 1, tokens: 2, boundaries: 3, entities: 4, subwords: 5, chunks: 6, levels: 7, embeddings: 8 };
/** The bytes `a..b` of the text. */
const cut = (a: number, b: number): string => dec.decode(enc.encode(TEXT).subarray(a, b));
const spanOf = (reading: string): [number, number] => {
  const m = /bytes (\d+) to (\d+)/.exec(reading);
  if (!m) throw new Error(`no bytes in: ${reading}`);
  return [Number(m[1]), Number(m[2])];
};
/** The annotations of layer `id` in a typed answer. */
const layer = (typed: TypedDocumentResult | undefined, id: string) => typed?.layers.find((l) => l.id === id)?.annotations ?? [];

/** The number the lesson writes between `before` and `after`, with or without commas, whatever its line breaks. */
function stated(before: string, after: string): number {
  const esc = (t: string): string => t.replace(/\s+/g, " ").replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const m = new RegExp(`${esc(before)}(\\d[\\d,]*)${esc(after)}`).exec(LESSON.prose);
  if (!m) throw new Error(`the lesson no longer says: ${before}N${after}`);
  return num(m[1]);
}
/** The graph's size and the processor's name, in bytes, on the machine the lesson was written on, as the lesson states them. */
const LESSON_TOTAL = stated("On the machine this lesson was written on it is ", ".");
const LESSON_NAME = stated("It was ", " bytes long on the machine this lesson was written on");

/** The lesson's rule: a graph is as many bytes longer or shorter than the lesson's as this machine's processor name is longer or shorter than the lesson's. */
export function graphSize(lessonTotal: number, lessonName: number, name: number): number {
  return lessonTotal - lessonName + name;
}
/** A printout with this machine's count of the graph's bytes, `size`, written as the lesson writes it, `lessonTotal`. */
export function asTheLesson(out: string, size: number, lessonTotal: number): string {
  return out.replaceAll(`${size} bytes`, `${lessonTotal} bytes`);
}

/** The first part named `name` under `p`, depth first. */
function partNamed(p: Part, name: string): Part | undefined {
  for (const c of p.parts ?? []) {
    if (c.name === name) return c;
    const found = partNamed(c, name);
    if (found) return found;
  }
  return undefined;
}

/** The processor the graph's last layer names, held to the one the server's Capabilities says it runs the lesson's model on. */
async function processor(stack: Stack, graph: Uint8Array): Promise<string> {
  const records = partNamed(walkGraph(graph), "layers")?.parts ?? [];
  const last = records[records.length - 1];
  assert.equal(partNamed(last, "layer")?.value, "turbo:embeddings<turbo:chunks>");
  const device = partNamed(last, "device")?.value ?? "";
  assert.ok(device, "the vectors' layer names the processor that computed them");
  const client = createClient(AnalysisService, createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }));
  const served = await client.capabilities({});
  assert.equal(served.bundles.find((b) => b.name === MODEL)?.execution?.deviceName, device, "the graph names the processor the server runs the model on");
  return device;
}

/** Holds `graph` to the lesson's rule on this machine, and gives the lesson's own count of the graph's bytes. */
async function lessonTotalFor(stack: Stack, graph: Uint8Array): Promise<number> {
  const name = enc.encode(await processor(stack, graph)).length;
  assert.equal(graph.length, graphSize(LESSON_TOTAL, LESSON_NAME, name), `the lesson's rule, for a processor name of ${name} bytes`);
  return LESSON_TOTAL;
}

/** Where `needle` first stands in `hay`, or -1. */
function indexOfBytes(hay: Uint8Array, needle: Uint8Array): number {
  outer: for (let i = 0; i + needle.length <= hay.length; i++) {
    for (let j = 0; j < needle.length; j++) if (hay[i + j] !== needle[j]) continue outer;
    return i;
  }
  return -1;
}

/** Where each vector's numbers stand in the graph's bytes, four bytes a number, from the typed answer. */
function vectorsAt(typed: TypedDocumentResult | undefined, graph: Uint8Array): { at: number; len: number }[] {
  return layer(typed, "turbo:embeddings<turbo:chunks>").map((a) => {
    const values = a.value.case === "vector" ? a.value.value.values : [];
    const bytes = new Uint8Array(Float32Array.from(values).buffer);
    return { at: indexOfBytes(graph, bytes), len: bytes.length };
  });
}

/** A number the lesson writes as a word. */
const WORDS: Record<string, number> = { three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9 };

test("the lesson's rule for the graph's size, held on invented lengths, since no test can change the processor", () => {
  says("It was 37 bytes long on the machine this lesson was written on, so if yours is 30 bytes long, your graph is 7 bytes shorter.");
  const example = stated("so if yours is ", " bytes long, your graph is");
  const shorter = stated("bytes long, your graph is ", " bytes shorter.");
  assert.equal(graphSize(LESSON_TOTAL, LESSON_NAME, example), LESSON_TOTAL - shorter, "the lesson's own example");
  assert.equal(graphSize(LESSON_TOTAL, LESSON_NAME, LESSON_NAME), LESSON_TOTAL);
  assert.equal(graphSize(11617, 37, 30), 11610);
  assert.equal(graphSize(11617, 37, 52), 11632);
  assert.equal(asTheLesson("The graph is 11632 bytes.\n\nSaved 11632 bytes as journey.graph.\n", 11632, 11617), "The graph is 11617 bytes.\n\nSaved 11617 bytes as journey.graph.\n");
  assert.equal(asTheLesson("378 bytes of text", 11632, 11617), "378 bytes of text");
});

// ---------------------------------------------------------------------
// The document graph (the opening)

test("The opening: the block sends the six paragraphs of the account to potion-base-8M, the one model served, so no Model menu appears", { skip: !BUNDLES }, async () => {
  says("If a **Model** menu appears, choose `potion-base-8M` to follow the numbers in this lesson.");
  says("The box above retells the journey in Jules Verne's *Around the World in Eighty Days*.");
  await onLesson(async (page, { graph }) => {
    assert.deepEqual(await offered(graph), [], "one embedding model served: no menu");
    const sent = calls(page, METHOD);
    await run(graph);
    const request = fromBinary(AnalyzePipelineRequestSchema, message(sent.bodies[0], true));
    assert.equal(request.model, MODEL);
    assert.equal(request.text, TEXT);
    assert.equal(await page.locator("li.lesson-need.unmet").count(), 0);
  });
});

// ---------------------------------------------------------------------
// Nine layers over one text

test("Nine layers over one text: 378 bytes, nine steps of default-v1, the layers table cell for cell, 207 annotations", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { graph }) => {
    await run(graph);
    assert.equal(enc.encode(TEXT).length, 378);
    says("The text is 378 bytes long, and the picture draws those bytes from left to right, with one row for each layer.");
    await seek(graph, 0);
    assert.equal(((await narration(graph).textContent()) ?? "").trim(), "The text as it was sent: 378 bytes. Every layer is a list of annotations on these bytes.");
    const want = LESSON.table("Nine layers over one text");
    const rows = await htmlTable(layersTable(graph));
    says("The call ran `default-v1`, a ready-made pipeline of nine steps. TurboEmbed calls a ready-made pipeline a profile.");
    assert.equal(rows.length, 9);
    assert.equal(want.length, 9);
    // Layer, written by and annotations, cell for cell; what each one is, as its layer's frame says it.
    assert.deepEqual(rows.map((r) => [r[0], r[1], r[4]]), want.map((r) => [strip(r[0]), strip(r[1]), r[2]]), "the lesson's table: layer, written by, annotations");
    const said = await narrations(graph);
    for (const [k, r] of want.entries()) {
      const count = Number(r[2]);
      assert.ok(said[k + 1].includes(`: ${count} annotations, each ${r[3]}.`), `the frame of ${strip(r[0])} says each one is ${r[3]}: ${said[k + 1]}`);
    }
    const total = rows.reduce((s, r) => s + Number(r[4]), 0);
    assert.equal(total, 207);
    says("That is 207 annotations in nine layers.");
    assert.equal(said[10], "9 layers over one text: 207 annotations. Point at an annotation to see what it refers to in the other layers.");
    assert.ok((await note(graph)).startsWith("9 layers over 378 bytes of text: 207 annotations."), await note(graph));
    // A vector of 256 numbers: its reading says so.
    assert.deepEqual(await readings(graph, LANE.embeddings), [0, 1, 2, 3].map((i) => `Vector ${i}, 256 numbers: the vector of chunk ${i}.`));
  });
});

test("Nine layers over one text: four chunks, the whole text of 87 tokens over the budget of 48 and three of 27, 30 and 30, one for each heading with its paragraph", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { graph }) => {
    await run(graph);
    const chunks = await readings(graph, LANE.chunks);
    assert.equal(chunks.length, 4);
    says("The block asked for chunks of at most 48 of the model's tokens, and the whole text has 87. So it was cut into three, with 27, 30 and 30 tokens, one for each heading with its paragraph. Those are chunks 1, 2 and 3. Chunk 0 is the whole text, kept as the parent of the three, and it has a vector too.");
    assert.equal(LESSON.runs[0].lines.get("max-tokens")?.[0], "48");
    assert.match(chunks[0], /^Chunk 0, bytes 0 to 378: sentences 0 to 7, 87 tokens of the model, over the budget\. It has vector 0\.$/);
    const tokens = chunks.slice(1).map((c) => Number(/, (\d+) tokens of the model/.exec(c)?.[1]));
    assert.deepEqual(tokens, [27, 30, 30]);
    assert.ok(tokens.every((t) => t <= 48), "each passage is within the budget");
    for (const [k, c] of chunks.slice(1).entries()) {
      assert.ok(c.includes(", under chunk 0.") && c.endsWith(` It has vector ${k + 1}.`), c);
      assert.ok(!c.includes("over the budget"), c);
    }
    // One for each heading with its paragraph: a chunk runs from a heading's first byte to its paragraph's last.
    const blocks = await readings(graph, LANE.structure);
    const headings = blocks.filter((b) => / a heading, /.test(b)).map(spanOf);
    const paragraphs = blocks.filter((b) => / a paragraph, /.test(b)).map(spanOf);
    assert.equal(headings.length, 3);
    assert.deepEqual(chunks.slice(1).map(spanOf), headings.map((h, k) => [h[0], paragraphs[k][1]]));
  });
});

// ---------------------------------------------------------------------
// Why it is called a graph

test("Why it is called a graph: pointing at Hong Kong reads entity 5 at bytes 283 to 292, tokens 53 and 54, sentence 6, chunk 3 under Across the Pacific, vector 3", { skip: !BUNDLES }, async () => {
  await onLesson(async (page, { graph }) => {
    const { complete } = await graphRun(page, graph);
    says("Point at `Hong Kong` in the row `turbo:entities`.");
    says("The line under the picture follows the links of that one annotation:");
    const hk = marks(graph, LANE.entities).nth(5);
    await page.mouse.move(1, 1);
    await hk.hover();
    const line = (await pointed(graph).textContent()) ?? "";
    assert.equal(line, 'Entity 5, "Hong Kong", bytes 283 to 292: tokens 53 and 54 ("Hong", "Kong"), in sentence 6, in chunk 3, which has vector 3.');
    says("It is entity 5, at bytes 283 to 292.");
    says("It is made of tokens 53 and 54, the words `Hong` and `Kong`.");
    says("Those tokens are in sentence 6.");
    says("Sentence 6 is in chunk 3, the passage under the heading `Across the Pacific`.");
    says("Chunk 3 has vector 3.");
    const chunk3 = spanOf((await readings(graph, LANE.chunks))[3]);
    assert.ok(cut(...chunk3).startsWith("## Across the Pacific\n\n"), cut(...chunk3));
    // The numbers stored in the graph, from the typed answer the page got.
    const typed = complete.typed;
    const entity = layer(typed, "turbo:entities")[5]?.value;
    assert.equal(entity?.case, "entity");
    if (entity?.case !== "entity") return;
    assert.deepEqual([entity.value.tokenStart, entity.value.tokenEnd], [53, 55]);
    says("The entity has a `token_start` of 53 and a `token_end` of 55. The end is not part of the range, so that is tokens 53 and 54.");
    const toks = layer(typed, "turbo:tokens");
    assert.deepEqual([53, 54].map((i) => { const v = toks[i]?.value; return v?.case === "token" ? v.value.sentenceIndex : undefined; }), [6, 6]);
    says("Each token has a `sentence_index`.");
    // Chunk 3 holds the range 5 to 8, and the range's end is not in it: the page names sentences 5 to 7.
    says("Each chunk has the range of its sentences: chunk 3 has a `sentence_start` of 5 and a `sentence_end` of 8, which is sentences 5, 6 and 7.");
    const chunk = layer(typed, "turbo:chunks")[3]?.value;
    assert.ok(chunk?.case === "chunk", "chunk 3 is a chunk");
    if (chunk?.case !== "chunk") return;
    assert.deepEqual([chunk.value.sentenceStart, chunk.value.sentenceEnd], [stated("chunk 3 has a `sentence_start` of ", " and"), stated("and a `sentence_end` of ", ", which is sentences")]);
    const named = /which is sentences ([\d, ]+) and (\d+)\./.exec(LESSON.prose);
    const listed = named ? [...named[1].split(", ").map(Number), Number(named[2])] : [];
    assert.deepEqual(listed, Array.from({ length: chunk.value.sentenceEnd - chunk.value.sentenceStart }, (_, k) => chunk.value.sentenceStart + k));
    assert.match((await readings(graph, LANE.chunks))[3], new RegExp(`: sentences ${listed[0]} to ${listed[listed.length - 1]}, `), "the page names chunk 3's sentences as the lesson does");
    says("A vector has the number of its chunk as its `target_index`.");
    const targets = layer(typed, "turbo:embeddings<turbo:chunks>").map((a) => (a.value.case === "vector" ? a.value.value.targetIndex : -1));
    assert.deepEqual(targets, layer(typed, "turbo:chunks").map((_, k) => k), "vector k is the vector of chunk k");
    // Counting from 0: the first sentence is sentence 0.
    assert.ok((await readings(graph, LANE.sentences))[0].startsWith("Sentence 0, bytes 0 to 32"));
    says("Numbers start at 0, as in most programming languages, so the first sentence is sentence 0.");
    await page.mouse.move(1, 1);
  });
});

test("Why it is called a graph: the chunks were made from the sentences, the subwords, the boundaries and the structure, the vectors from the chunks and the subwords, and the picture lights them as each comes in", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { graph }) => {
    await run(graph);
    const rows = await htmlTable(layersTable(graph));
    const from = new Map(rows.map((r) => [r[0], r[5].split(", ")]));
    says("The chunks were made from the sentences, the subwords, the boundaries and the structure.");
    assert.deepEqual(from.get("turbo:chunks"), ["turbo:sentences", "turbo:subwords", "turbo:boundaries", "turbo:structure"]);
    says("The vectors were made from the chunks and the subwords.");
    assert.deepEqual(from.get("turbo:embeddings<turbo:chunks>")?.sort(), ["turbo:chunks", "turbo:subwords"]);
    says("As each layer comes in, the picture lights up the layers it was made from.");
    for (const [id, k] of [["turbo:chunks", LANE.chunks], ["turbo:embeddings<turbo:chunks>", LANE.embeddings]] as [string, number][]) {
      await seek(graph, k + 1);
      const lit = await lanes(graph).evaluateAll((ls) => ls.flatMap((l, j) => (l.classList.contains("source") ? [j] : [])));
      assert.deepEqual(lit.sort(), (from.get(id) ?? []).map((r) => rows.findIndex((x) => x[0] === r)).sort(), `the frame of ${id} lights the lanes it was made from`);
    }
    says("The table under the picture lists them in the column **made from**, beside the step and the model.");
    assert.deepEqual(await layersTable(graph).locator("thead th").allTextContents(), ["layer", "written by", "version", "model", "annotations", "made from"]);
    // The model column: the layers made with the model name it; the others are empty.
    assert.deepEqual(rows.filter((r) => r[3]).map((r) => [r[0], r[3]]), [["turbo:subwords", `minishlab/${MODEL}`], ["turbo:embeddings<turbo:chunks>", `minishlab/${MODEL}`]]);
  });
});

// ---------------------------------------------------------------------
// The graph as bytes

test("The graph as bytes: the graph is the lesson's size by the lesson's rule for this machine's processor, sent and back byte for byte; the receipt's result_id is their SHA-256; a second run gives the same bytes", { skip: !BUNDLES }, async () => {
  await onLesson(async (page, { graph, roundtrip }, stack) => {
    const { complete, file } = await graphRun(page, graph);
    says("The line over the first picture says how many bytes your graph has. On the machine this lesson was written on it is 11,617. Yours may be a few bytes longer or shorter, for a reason that comes up below.");
    assert.equal(await lessonTotalFor(stack, complete.graph), LESSON_TOTAL);
    const n = grouped(file.length);
    assert.ok((await note(graph)).endsWith(`The graph is ${n} bytes.`), await note(graph));
    assert.deepEqual(file, complete.graph);
    assert.ok(LESSON.captions[1].startsWith("The graph's bytes as one strip cut into its parts"), LESSON.captions[1]);
    const got = answers(page, ROUNDTRIP);
    await run(roundtrip);
    assert.equal(await status(roundtrip).textContent(), `${n} bytes sent, ${n} came back: every byte is the same.`);
    says("The server sent back as many bytes as it was sent, and the block compared the two, one byte at a time. Every byte is the same.");
    const back = fromBinary(DocumentGraphResponseSchema, await got[0]);
    assert.deepEqual(back.graph, file);
    assert.equal(back.layers.length, 9);
    assert.equal(back.views.length, 1);
    says("The answer of the first block has it already, though the picture does not show it. Its receipt has a `result_id`, and that is the SHA-256 of the graph's bytes written in hexadecimal.");
    assert.equal(createHash("sha256").update(file).digest("hex"), complete.typed?.receipt?.result?.resultId);
    assert.ok(!(await graph.locator(".turbo-answer").innerText()).includes(complete.typed?.receipt?.result?.resultId ?? "-"), "the picture does not show the result_id");
    says("Run the first block again and you get the same bytes again.");
    const again = await graphRun(page, graph);
    assert.deepEqual(again.file, file);
  });
});

test("The graph as bytes: TGRF, the version 3, the source of 378 bytes, one view, the layers nine tenths of the file; the boundaries 44 bytes in a record of 245; the largest record the last, its body holding the 4,096 bytes of four vectors of 256 numbers", { skip: !BUNDLES }, async () => {
  await onLesson(async (page, { graph, roundtrip }) => {
    const { complete, file } = await graphRun(page, graph);
    await run(roundtrip);
    const rows = await htmlTable(partsTable(roundtrip));
    const said = await narrations(roundtrip);
    // The two records the lesson prints.
    const [graphFence, layerFence] = LESSON.fences("The graph as bytes", "rust source=analysis/core/src/export/records.rs item=DocumentGraph").concat(LESSON.fences("The graph as bytes", "rust source=analysis/core/src/export/records.rs item=LayerRecord"));
    assert.ok(graphFence.includes("pub version: u16,"), "the version is a u16: two bytes");
    assert.ok(/pub layers: Vec<LayerRecord>/.test(graphFence));
    assert.deepEqual([...layerFence.matchAll(/^\s+pub (\w+):/gm)].map((m) => m[1]), ["layer", "instance", "schema", "len", "status", "provenance", "body"]);
    says("The first four bytes are the letters `TGRF`.");
    assert.equal(dec.decode(file.subarray(0, 4)), "TGRF");
    assert.deepEqual(partRow(rows, "magic").slice(1, 3), ["0", "4"]);
    // The lens at rest on the first frame shows them, one cell a byte.
    await seek(roundtrip, 0);
    assert.deepEqual((await roundtrip.locator(".tp-lens .tp-cell .c").allTextContents()).slice(0, 4), ["T", "G", "R", "F"]);
    assert.equal(await roundtrip.locator(".tp-lens-caption").textContent(), `Bytes 0 to 16 of ${grouped(file.length)}, enlarged.`);
    // The sixteen bytes it enlarges are the graph's first sixteen: the magic, the version 3 and the source's length 378, then the text.
    const hex = await roundtrip.locator(".tp-lens .tp-cell .h").allTextContents();
    assert.deepEqual(hex, [...file.subarray(0, 16)].map((b) => b.toString(16).padStart(2, "0")));
    assert.deepEqual(hex.slice(6, 10), ["7a", "01", "00", "00"]);
    assert.equal(dec.decode(file.subarray(10, 16)), TEXT.slice(0, 6));
    says("The next two bytes are the `version` of the format, 3.");
    assert.equal(new DataView(file.buffer, file.byteOffset).getUint16(4, true), 3);
    assert.deepEqual(partRow(rows, "format version").slice(1, 3), ["4", "2"]);
    assert.deepEqual((await roundtrip.locator(".tp-lens .tp-cell .h").allTextContents()).slice(4, 6), ["03", "00"]);
    assert.equal(said[1], "It starts with the letters TGRF and the version of the format, 3.");
    says("The **source** is the text as it was sent, 378 bytes.");
    assert.equal(new DataView(file.buffer, file.byteOffset).getUint32(6, true), 378, "the source bytes' length");
    assert.equal(dec.decode(file.subarray(10, 10 + 378)), TEXT);
    assert.equal(said[2], "Then the text as it was sent, 378 bytes. A graph always carries its text.");
    says("This document has one view, the text as sent.");
    assert.equal(said[3], "Then the views: 1, the text as sent.");
    // The layers: the row of their count and a row a layer, all the bytes after the six parts before them.
    says("The **layers** are all the other bytes, nine tenths of the file.");
    const head = rows.slice(0, 6).reduce((s, r) => s + num(r[2]), 0);
    const layers = file.length - head;
    assert.equal(rows.slice(6).reduce((s, r) => s + num(r[2]), 0), layers);
    assert.equal(Math.round((layers / file.length) * 10), 9, `nine tenths: ${layers} of ${file.length}`);
    assert.equal(said[4], `The other ${grouped(layers)} bytes are the 9 layers. Each has a header that says who wrote it, and a body with its annotations, drawn darker.`);
    says("Each layer is one record:");
    assert.equal(rows.length - 7, 9);
    assert.deepEqual(rows[6].slice(0, 3), ["layer count", String(head), "4"]);
    says("In a short document the header can be larger than the annotations. The eight boundaries take 44 bytes, and their whole record is 245.");
    const boundaries = partRow(rows, "turbo:boundaries");
    assert.deepEqual([boundaries[2], boundaries[4]], [String(stated("their whole record is ", ".")), String(stated("The eight boundaries take ", " bytes"))]);
    assert.ok(num(boundaries[2]) - num(boundaries[4]) > num(boundaries[4]), "the header is larger than the annotations");
    says("The largest record is the last one: four vectors of 256 numbers, at four bytes per number, are 4,096 bytes by themselves.");
    const last = rows[rows.length - 1];
    assert.equal(last[0], "turbo:embeddings<turbo:chunks>");
    assert.equal(Math.max(...rows.slice(7).map((r) => num(r[2]))), num(last[2]), "the largest record is the last");
    assert.equal(rows.slice(7, -1).filter((r) => num(r[2]) === num(last[2])).length, 0, "and no other is as large");
    assert.equal(said[5], `The largest is turbo:embeddings<turbo:chunks>: ${last[2]} bytes for 4 annotations.`);
    // The four vectors' numbers, as the typed answer has them, stand in the last record's body: 4 x 256 x 4 bytes.
    assert.equal(4 * 256 * 4, stated("at four bytes per number, are ", " bytes by themselves."));
    const bodyFrom = Number(last[1]) + num(last[2]) - num(last[4]);
    const vectors = vectorsAt(complete.typed, file);
    assert.equal(vectors.length, 4);
    for (const v of vectors) {
      assert.equal(v.len, 256 * 4, "256 numbers of four bytes");
      assert.ok(v.at >= bodyFrom && v.at + v.len <= file.length, `a vector's numbers lie in the last body: at ${v.at}, the body from ${bodyFrom}`);
    }
    assert.equal(new Set(vectors.map((v) => v.at)).size, 4, "four vectors, four places");
  });
});

test("The graph as bytes: Every field of the graph lists device in the last layer, the processor the server runs the model on, its bytes the name's and four of its length", { skip: !BUNDLES }, async () => {
  says("For the vectors it also names the processor that computed them. Open **Every field of the graph** under the strip and find `device` in the last layer. That name is why a graph's size differs from one machine to the next.");
  await onLesson(async (page, { graph, roundtrip }, stack) => {
    const { file } = await graphRun(page, graph);
    const name = await processor(stack, file);
    await run(roundtrip);
    await roundtrip.locator("details.tp-fields summary").click();
    await roundtrip.locator("details.tp-fields .tp-wire").waitFor();
    const devices = roundtrip.locator("details.tp-fields span.wire").filter({ has: page.locator(":scope > b", { hasText: /^device$/ }) });
    assert.equal(await devices.count(), 1, "one layer names a device");
    const [value, size, title, layerName] = await devices.evaluate((w) => {
      // The record the leaf is in: the nearest fold whose name is `layer N`.
      let d = w.closest("details");
      while (d && !/^layer \d+$/.test(d.querySelector(":scope > summary b")?.textContent ?? "")) d = d.parentElement?.closest("details") ?? null;
      return [w.querySelector(".muted")?.textContent?.trim() ?? "", w.querySelector(".size")?.textContent ?? "", w.getAttribute("title") ?? "", d?.querySelector(":scope > summary .muted")?.textContent?.trim() ?? ""];
    });
    assert.equal(value, name);
    assert.equal(layerName, "turbo:embeddings<turbo:chunks>#", "the device is in the last layer");
    const bytes = enc.encode(name).length;
    assert.equal(size, `${bytes + 4} B`, "the name's bytes and the four that give its length");
    const span = /^bytes (\d+)\.\.(\d+):/.exec(title);
    assert.equal(span ? Number(span[2]) - Number(span[1]) : NaN, bytes + 4);
    assert.equal(file.length, graphSize(LESSON_TOTAL, LESSON_NAME, bytes), "the graph's size by the lesson's rule");
  });
});

test("The graph as bytes: InspectDocumentGraph answers the bytes with the same nine layers the first block got", { skip: !BUNDLES }, async () => {
  says("`InspectDocumentGraph` takes the bytes and answers with the same nine layers that the first block got, in the view and the offset unit you ask for.");
  await onLesson(async (page, { graph }, stack) => {
    const { complete, file } = await graphRun(page, graph);
    const body = toBinary(InspectDocumentGraphRequestSchema, create(InspectDocumentGraphRequestSchema, { docId: "lesson", graph: file, view: 0, offsets: OffsetMode.UTF8 }));
    const answer = await fetch(`${stack.url}/turbo.result.v1.AnalysisService/InspectDocumentGraph`, { method: "POST", headers: { "content-type": "application/proto" }, body });
    assert.equal(answer.status, 200, await answer.clone().text());
    const typed = fromBinary(TypedDocumentResultSchema, new Uint8Array(await answer.arrayBuffer()));
    const first = complete.typed?.layers ?? [];
    assert.equal(typed.layers.length, 9);
    assert.deepEqual(typed.layers.map((l) => l.id), first.map((l) => l.id));
    for (const [k, l] of typed.layers.entries()) assert.ok(equals(TypedLayerSchema, l, first[k]), `the layer ${l.id} is the same as the first block's`);
  });
});

// ---------------------------------------------------------------------
// A graph that is not whole is refused

test("A graph that is not whole is refused: 0, 4 and 100 are refused with the lesson's words and nothing back; 9000, in the body of the last layer, is taken and comes back with the change", { skip: !BUNDLES }, async () => {
  await onLesson(async (page, { graph, roundtrip }, _stack, errors) => {
    const { complete, file } = await graphRun(page, graph);
    const all = grouped(file.length);
    for (const [at, told, quote, part] of [
      [0, "Put `0` in the box and click **Run**.", "not a document graph (bad magic)", "the magic"],
      [4, "Try `4`. That byte holds the version, and the 3 becomes a 2.", "document graph format 2, this build reads 3", "the format version"],
      [100, "Try `100`. That byte is a letter of the text", "the source bytes are not the source text's UTF-8", "the source bytes"],
    ] as [number, string, string, string][]) {
      says(told);
      await change(roundtrip).fill(String(at));
      await refused(roundtrip, errors);
      assert.equal(await status(roundtrip).textContent(), "The server refused the graph.");
      assert.equal(await roundtrip.locator(".tp-refused-head").textContent(), "The server refused the graph: INVALID_ARGUMENT");
      assert.ok(((await roundtrip.locator(".tp-message").textContent()) ?? "").includes(quote), `change ${at}`);
      assert.equal(await roundtrip.locator(".tp-strip-back").count(), 0, "nothing came back");
      const said = await narrations(roundtrip);
      assert.equal(said.length, 8);
      assert.equal(said[6], `The block flipped one bit of byte ${at}, in ${part}, and sent all ${all} bytes.`);
    }
    says("Byte 0 is the `T` of `TGRF`, and it becomes a `U`. The server answers `INVALID_ARGUMENT` and says why: `not a document graph (bad magic)`.");
    says("The server says `document graph format 2, this build reads 3`.");
    says("The server says that `the source bytes are not the source text's UTF-8`.");
    assert.equal(cut(90, 97), "servant", "byte 100 of the graph is byte 90 of the text, the first of servant");
    // 9000: accepted.
    says("Now try `9000`. That byte is in the body of the last layer, among the numbers of the vectors. This time the server accepts the graph, and the bytes that come back are the bytes you sent, with your change in them.");
    const got = answers(page, ROUNDTRIP);
    await change(roundtrip).fill("9000");
    await run(roundtrip);
    const back = fromBinary(DocumentGraphResponseSchema, await got[0]).graph;
    const flipped = file.slice();
    flipped[9000] ^= 1;
    assert.deepEqual(back, flipped);
    says("The file has no checksum of its own, so to catch a change like this one, store the `result_id` beside the graph, and compare the hash when you load it.");
    assert.equal(createHash("sha256").update(file).digest("hex"), complete.typed?.receipt?.result?.resultId);
    assert.notEqual(createHash("sha256").update(back).digest("hex"), complete.typed?.receipt?.result?.resultId, "the hash tells the changed graph from the saved one");
    assert.equal(await status(roundtrip).textContent(), `${all} bytes sent, ${all} came back: every byte is the same.`);
    assert.equal(await roundtrip.locator(".tp-saved").textContent(), "1 byte differs from the graph the first block saved: byte 9000.");
    const said = await narrations(roundtrip);
    assert.equal(said[6], `The block flipped one bit of byte 9000, in the body of turbo:embeddings<turbo:chunks>, and sent all ${all} bytes.`);
    assert.equal(said[8], "Compared one by one, every byte is the same as the byte that was sent. Your change is still in them.");
    const rows = await htmlTable(partsTable(roundtrip));
    const last = rows[rows.length - 1];
    assert.ok(Number(last[1]) + num(last[2]) - num(last[4]) <= 9000, "byte 9000 lies in the last layer's body");
    // Among the numbers of the vectors: byte 9000 is one of the four bytes of a number of one vector.
    const vectors = vectorsAt(complete.typed, file);
    assert.equal(vectors.filter((v) => v.at >= 0 && v.at <= 9000 && 9000 < v.at + v.len).length, 1, `byte 9000 among the vectors' numbers: ${JSON.stringify(vectors)}`);
  });
});

// ---------------------------------------------------------------------
// The graph in other formats

test("The graph in other formats: the seven formats of ListOutputFormats that this graph has the layers for; the tsv file is 2,183 bytes, a line of column names and 71 lines, token 10 London is B-location, Hong Kong B-location and I-location, every word outside a name O, pos, lemma and stem empty", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { graph, export: exp }) => {
    await run(graph);
    await run(exp, ".fc-card");
    says("The choices under **Format** come from one more call, `ListOutputFormats`. It lists the formats that the server can write and the layers that each of them needs. This graph has the layers for these seven:");
    const formats = await htmlTable(exp.locator("table.fc-formats"));
    const want = LESSON.table("The graph in other formats");
    assert.deepEqual(formats.map((r) => [r[0], r[2]]), want.map((r) => [strip(r[0]), strip(r[1])]));
    assert.deepEqual(await exp.locator("select option").evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value).sort()), want.map((r) => strip(r[0])).sort());
    // The tsv file the lesson's block asks for.
    const printed = LESSON.fences("Optional: run it from a terminal", "text")[2].split("\n")[0];
    assert.equal(printed, "tsv, text/tab-separated-values; charset=utf-8, 2183 bytes, 72 lines.");
    assert.equal(await formatNote(exp), "journey.tsv: 2,183 bytes, 72 lines, text/tab-separated-values; charset=utf-8.");
    const rows = await htmlTable(exp.locator("table.fc-table"));
    const head = await exp.locator("table.fc-table th").allTextContents();
    says("The `tsv` file has a line of column names and then 71 lines, one for each word:");
    assert.equal(rows.length, 71);
    assert.ok(LESSON.captions[2].includes("a table of its 71 words, one line per word, with the place names tagged in the column entity"));
    says("Scroll to token 10. It is `London`, and its column `entity` reads `B-location`.");
    const col = (name: string): number => head.indexOf(name);
    const token10 = rows.find((r) => r[col("token")] === "10") ?? [];
    assert.deepEqual([token10[col("text")], token10[col("entity")]], ["London", "B-location"]);
    // BIO: B for a name's first word, I for its later words, O outside any name. The nine cities have twelve words.
    says("`Hong Kong`, tokens 53 and 54, reads `B-location` and then `I-location`.");
    assert.deepEqual(rows.filter((r) => ["53", "54"].includes(r[col("token")])).map((r) => [r[col("text")], r[col("entity")]]), [["Hong", "B-location"], ["Kong", "I-location"]]);
    const tags = rows.map((r) => r[col("entity")]);
    assert.deepEqual(["B-location", "I-location", "O"].map((t) => tags.filter((x) => x === t).length), [9, 3, 59], "nine names, three of two words");
    says("Three columns are empty: `pos`, `lemma` and `stem`.");
    for (const name of ["pos", "lemma", "stem"]) assert.ok(rows.every((r) => r[col(name)] === ""), `the column ${name} is empty on every line`);
    says("The chunks and the vectors are in the graph, and this table has no column for them.");
    assert.ok(!head.some((h) => /chunk|vector|embedding/.test(h)), head.join(" "));
    // Each of the seven formats runs on this graph.
    for (const id of want.map((r) => strip(r[0]))) {
      await exp.locator("select").selectOption(id);
      await run(exp, ".fc-card");
      assert.match(await formatNote(exp), /^journey\.\w+: [\d,]+ bytes, [\d,]+ lines?, .+\.$/, `${id} ran`);
    }
  });
});

// ---------------------------------------------------------------------
// Optional: run it from a terminal

/** What a command of the lesson prints, typed into a shell in `cwd` as a reader would: the built example stands in for `cargo run`, and `server` for the lesson's. */
function program(command: string, server: string, cwd: string): Promise<string> {
  const flat = command.replace(/\\\n\s*/g, "").trim();
  const m = /^cargo run -p turbo-manual-examples --example (\w+) --(.*)$/.exec(flat);
  if (!m) throw new Error(`not a command of the examples: ${flat}`);
  const line = `cd "${cwd}" && "${EXAMPLES}/examples/${m[1]}"${m[2]} --server ${server}`;
  return new Promise((resolve, reject) => {
    const child = spawn("sh", ["-c", line], { stdio: ["ignore", "pipe", "pipe"] });
    const [out, err] = [[] as string[], [] as string[]];
    child.stdout?.on("data", (d) => out.push(dec.decode(d)));
    child.stderr?.on("data", (d) => err.push(dec.decode(d)));
    child.once("exit", (code) => (code === 0 ? resolve(out.join("")) : reject(new Error(`${line}: exit ${code}: ${err.join("")}`))));
  });
}

test("Optional: run it from a terminal: the graph, roundtrip and export programs, run with the lesson's commands in one folder, print the lesson's fences and pass the file between them", { skip: !BUNDLES }, async () => {
  const commands = LESSON.fences("Optional: run it from a terminal", "sh");
  const printed = LESSON.fences("Optional: run it from a terminal", "text");
  assert.equal(commands.length, 3);
  assert.equal(printed.length, 3);
  says("The [graph program](../examples/graph.rs) makes the first block's call, prints the layers and saves the graph in the file named by `--save`:");
  says("The [roundtrip program](../examples/roundtrip.rs) reads that file and sends it:");
  says("The [export program](../examples/export.rs) reads the same file and prints the file the server made of it:");
  const dir = mkdtempSync(`${tmpdir()}/turbo-e2e-graph-`);
  try {
    await onLesson(async (page, { graph, roundtrip, export: exp }, stack) => {
      // The commands the lesson prints pass what the blocks' commands pass.
      for (const [k, block] of [graph, roundtrip, exp].entries()) {
        const shown = options(await shownCommand(block)).filter(([key]) => key !== "model");
        assert.deepEqual(shown, options(commands[k].replace(/\\\n\s*/g, "")), `the command of ${LESSON.runs[k].name}`);
      }
      const graphOut = await program(commands[0], stack.grpc, dir);
      const saved = new Uint8Array(readFileSync(`${dir}/journey.graph`));
      // The lesson prints its own machine's count of the graph's bytes, and says so: this machine's count stands in for it by the rule.
      says("The count of the graph's bytes, here and in the next output, is the one from the machine this lesson was written on, as [The graph as bytes](#the-graph-as-bytes) explains.");
      const total = await lessonTotalFor(stack, saved);
      assert.equal(asTheLesson(graphOut, saved.length, total), printed[0], "the graph program prints what the lesson shows");
      // The same request gives the same bytes: the file is the page's.
      const { file } = await graphRun(page, graph);
      assert.deepEqual(saved, file, "the program's file is the page's graph, byte for byte");
      assert.equal(await note(graph), graphOut.split("\n")[0].replace(`${saved.length} bytes.`, `${grouped(saved.length)} bytes.`), "the block's note is the program's first line, the number grouped");
      assert.equal(asTheLesson(await program(commands[1], stack.grpc, dir), saved.length, total), printed[1], "the roundtrip program prints what the lesson shows");
      const exported = await program(commands[2], stack.grpc, dir);
      assert.ok(exported.startsWith(printed[2]), `the export program's first lines are the lesson's:\n${exported.slice(0, 400)}`);
      says("These are its first lines:");
      // The file after the program's line is the file the block shows.
      await run(exp, ".fc-card");
      const rows = await htmlTable(exp.locator("table.fc-table"));
      const lines = exported.split("\n").slice(2).filter(Boolean);
      assert.equal(lines.length, rows.length + 1);
      assert.deepEqual(lines.slice(1).map((l) => l.split("\t")), rows);
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------
// Where to go next

test("Where to go next: without the two ## lines the structure goes from nine annotations to five and the sentences from eight to six, the three chunks still end where the paragraphs end, and the new graph, of another size, still comes back byte for byte", { skip: !BUNDLES }, async () => {
  says("In the first block, delete the two lines that start with `##` and click **Run**. The structure layer goes from nine annotations to five, since the two inner sections and their headings are gone, and the text has six sentences where it had eight. The three chunks are still cut where the paragraphs end. Then run the second block again: the graph has another size, and it still comes back byte for byte.");
  const blocks = /goes from (\w+) annotations to (\w+),/.exec(LESSON.prose)?.slice(1).map((w) => WORDS[w]) ?? [];
  const sentences = /the text has (\w+) sentences where it had (\w+)\./.exec(LESSON.prose)?.slice(1).map((w) => WORDS[w]) ?? [];
  const passages = WORDS[/The (\w+) chunks are still cut where the paragraphs end\./.exec(LESSON.prose)?.[1] ?? ""];
  await onLesson(async (page, { graph, roundtrip }) => {
    const first = await graphRun(page, graph);
    assert.deepEqual([(await readings(graph, LANE.structure)).length, (await readings(graph, LANE.sentences)).length], [blocks[0], sentences[1]], "before: nine blocks, eight sentences");
    const kept = LINES.filter((l) => !l.startsWith("## "));
    assert.equal(kept.length, LINES.length - 2);
    await boxes(graph).fill(kept.join("\n"));
    const { file } = await graphRun(page, graph);
    const structure = await readings(graph, LANE.structure);
    assert.deepEqual([structure.length, (await readings(graph, LANE.sentences)).length], [blocks[1], sentences[0]], "after: five blocks, six sentences");
    assert.equal(structure.filter((b) => / a section, /.test(b)).length, 1, "the two inner sections are gone: the document's is left");
    assert.equal(structure.filter((b) => / a heading, /.test(b)).length, 1, "and their headings: the title's is left");
    // Chunk 0 is the whole text; the passages after it each end where a paragraph ends.
    const chunks = (await readings(graph, LANE.chunks)).map(spanOf);
    assert.equal(chunks.length - 1, passages, "three passages");
    const ends = new Set(structure.filter((b) => / a paragraph, /.test(b)).map((b) => spanOf(b)[1]));
    for (const [k, c] of chunks.slice(1).entries()) assert.ok(ends.has(c[1]), `passage ${k + 1} ends at byte ${c[1]}, where a paragraph ends: ${[...ends].join(", ")}`);
    assert.notEqual(file.length, first.file.length, "the graph has another size");
    await run(roundtrip);
    assert.equal(await status(roundtrip).textContent(), `${grouped(file.length)} bytes sent, ${grouped(file.length)} came back: every byte is the same.`);
  });
});

test("Where to go next: pointing at a part of the strip shows where its bytes start; other changes are refused, each with its own reason, or taken", { skip: !BUNDLES }, async () => {
  says("In the second block, try other numbers in **Change byte**. Point at a part of the strip to see where its bytes start. Some changes the server refuses, each with its own reason, and some it accepts.");
  await onLesson(async (page, { graph, roundtrip }, _stack, errors) => {
    await run(graph);
    await run(roundtrip);
    const rows = await htmlTable(partsTable(roundtrip));
    const parts = roundtrip.locator("table.tp-table tr:has(td)");
    for (const k of [2, 6, 9, rows.length - 1]) {
      const said = await pointedRow(page, parts, k, pointed(roundtrip));
      assert.ok(said.includes(`: bytes ${rows[k][1]} to `), `the part ${rows[k][0]} starts at byte ${rows[k][1]}: ${said}`);
    }
    await page.mouse.move(1, 1);
    // A byte in the third layer's record and one in the subwords' body are refused, each for its own reason; one in the tokens' body is taken.
    const reasons: string[] = [];
    for (const at of [3300, 4526]) {
      await change(roundtrip).fill(String(at));
      await refused(roundtrip, errors);
      reasons.push((await roundtrip.locator(".tp-message").textContent()) ?? "");
    }
    assert.notEqual(reasons[0], reasons[1], `each its own reason: ${reasons.join(" | ")}`);
    for (const r of reasons) assert.ok(!/bad magic|format 2|source bytes/.test(r), `another reason than the lesson's three: ${r}`);
    await change(roundtrip).fill("1500");
    await run(roundtrip);
    const all = grouped(num(rows[rows.length - 1][1]) + num(rows[rows.length - 1][2]));
    assert.equal(await status(roundtrip).textContent(), `${all} bytes sent, ${all} came back: every byte is the same.`);
  });
});

test("Where to go next: markdown and brat run on the graph, and neither has the vectors", { skip: !BUNDLES }, async () => {
  says("In the third block, choose `markdown` and click **Run**, then `brat`. The report is made for a person and the standoff file for a tool, and neither has the vectors.");
  await onLesson(async (_page, { graph, export: exp }) => {
    await run(graph);
    for (const [id, ext] of [["markdown", "md"], ["brat", "ann"]]) {
      await exp.locator("select").selectOption(id);
      await run(exp, ".fc-card");
      assert.ok((await formatNote(exp)).startsWith(`journey.${ext}: `), await formatNote(exp));
      const text = (await exp.locator(".fc-text").textContent()) ?? "";
      assert.ok(text.length > 0);
      assert.ok(!/vector|embedding/i.test(text), `the ${id} file has no vectors`);
    }
    // The brat file is the place names, one line each, at their bytes.
    const lines = await exp.locator(".fc-text .fc-t").allTextContents();
    const places = lines.filter((l) => /^T\d+\tlocation /.test(l));
    assert.equal(places.length, 9);
    assert.ok(places.includes("T6\tlocation 283 292\tHong Kong"), places.join(" | "));
  });
});

test("Nine layers over one text: a click on the name turbo:chunks lists the four chunks under the block, and the column details has the lesson's 87, 27, 30 and 30 tokens", { skip: !BUNDLES }, async () => {
  says("To see these numbers, click the name `turbo:chunks` at the left of its row. The table at the bottom of the block then lists the four chunks, and its column **details** has the tokens of each.");
  const whole = stated("and the whole text has ", ". So it was cut into three");
  const parts = /cut into three, with (\d+), (\d+) and (\d+) tokens/.exec(LESSON.prose)?.slice(1).map(Number) ?? [];
  await onLesson(async (_page, { graph }) => {
    await run(graph);
    await laneButtons(graph).filter({ has: graph.page().locator("code", { hasText: /^turbo:chunks$/ }) }).click();
    const head = await itemsTable(graph).locator("thead th").allTextContents();
    const details = head.indexOf("details");
    assert.ok(details >= 0, `the items table has a column details: ${head.join(" | ")}`);
    const rows = await htmlTable(itemsTable(graph));
    assert.equal(rows.length, 4, "the four chunks");
    assert.deepEqual(rows.map((r) => Number(/^(\d+) tokens of the model/.exec(r[details])?.[1])), [whole, ...parts], rows.map((r) => r[details]).join(" | "));
  });
});

test("Why it is called a graph: the row of place names has the nine cities, from the server's own list, and not India or the Red Sea, which the text names", { skip: !BUNDLES }, async () => {
  says("That row comes from a list of cities built into the server, which is why `India` and `the Red Sea` are not in it.");
  await onLesson(async (page, { graph }) => {
    const { complete } = await graphRun(page, graph);
    const entities = layer(complete.typed, "turbo:entities");
    const names = entities.map((a) => (a.value.case === "entity" ? a.value.value.canonical : ""));
    // The nine cities of the journey, in the order of the text.
    assert.deepEqual(names, ["London", "Brindisi", "Suez", "Bombay", "Calcutta", "Hong Kong", "Yokohama", "San Francisco", "New York"]);
    assert.ok(entities.every((a) => a.value.case === "entity" && a.value.value.kind === "location"), "each a place");
    const said = await readings(graph, LANE.entities);
    assert.equal(said.length, 9, "nine places in the row");
    // India and the Red Sea are in the text, and no annotation of the row lies on either.
    for (const place of ["India", "Red Sea"]) {
      const at = enc.encode(TEXT.slice(0, TEXT.indexOf(place))).length;
      assert.ok(TEXT.includes(`${place === "Red Sea" ? "the " : ""}${place}`), `the text names ${place}`);
      const len = enc.encode(place).length;
      for (const r of said) {
        const [a, b] = spanOf(r);
        assert.ok(b <= at || a >= at + len, `nothing on ${place}: ${r}`);
      }
      assert.ok(!names.includes(place));
    }
  });
});

test("The graph in other formats: the jsonld file has the annotations of the sentences, tokens, entities and chunks, as many as the first block's, and the provenance of every layer", { skip: !BUNDLES }, async () => {
  const row = LESSON.table("The graph in other formats").find((r) => strip(r[0]) === "jsonld") ?? [];
  assert.equal(row[2], "the sentences, tokens, entities and chunks as JSON-LD, with the provenance of every layer");
  const named = /^the (.*) as JSON-LD/.exec(row[2])?.[1].replace(" and ", ", ").split(", ").map((w) => `turbo:${w}`) ?? [];
  assert.deepEqual(named, ["turbo:sentences", "turbo:tokens", "turbo:entities", "turbo:chunks"]);
  await onLesson(async (_page, { graph, export: exp }) => {
    await run(graph);
    const counts = new Map((await htmlTable(layersTable(graph))).map((r) => [r[0], Number(r[4])]));
    await exp.locator("select").selectOption("jsonld");
    await run(exp, ".fc-card");
    const file = await downloaded(exp.locator("button.fc-save"));
    assert.equal(file.name, "journey.jsonld");
    const doc = JSON.parse(dec.decode(file.bytes)) as { layers: Record<string, unknown[]>; provenance: { layer: string }[] };
    assert.deepEqual(Object.keys(doc.layers), named, "exactly the four layers the lesson names");
    assert.deepEqual(named.map((l) => doc.layers[l].length), named.map((l) => counts.get(l)), "as many as the first block's");
    assert.deepEqual(named.map((l) => counts.get(l)), [8, 71, 9, 4]);
    const provenance = new Set(doc.provenance.map((p) => p.layer));
    for (const l of counts.keys()) assert.ok(provenance.has(l), `the provenance names ${l}`);
    assert.equal(counts.size, 9, "every layer of the nine");
  });
});

const WINDSOR = "Kevin Windsor of the University of Leeds left Windsor for Leeds.";
for (const touch of [false, true]) {
  test(`every overlapping entity is reachable by ${touch ? "touch" : "mouse"} and keyboard in the graph and table`, { skip: !BUNDLES }, async () => {
    const stack = await Stack.start({ models: MODELS });
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, { width: touch ? 390 : 1280, height: touch ? 844 : 800, touch, reducedMotion: "reduce" }, errors);
      const graph = (await openLesson(page, stack.url, PATH, 3))("graph");
      says(WINDSOR);
      await boxes(graph).fill(WINDSOR);
      const { complete } = await graphRun(page, graph);
      const all = layer(complete.typed, "turbo:entities");
      assert.equal(all.length, 7);
      const lane = graph.locator(".sc-track.sc-k-entities");
      const ink = lane.locator(".sc-mark");
      assert.equal(await ink.count(), all.length);
      const rects = await ink.evaluateAll((ms) => ms.map((m) => m.getBoundingClientRect().toJSON()));
      for (let i = 0; i < rects.length; i++) {
        const a = rects[i];
        for (const b of rects.slice(i + 1)) assert.ok(a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top, `mark ${i} is obscured`);
      }
      const name = graph.locator(".sc-label.sc-k-entities button");
      if (touch) await name.tap();
      else await name.click();
      const table = itemsTable(graph);
      const rows = table.locator("tbody tr");
      assert.equal(await rows.count(), 7);
      const selected = async (i: number) => {
        assert.equal(await rows.nth(i).getAttribute("aria-selected"), "true", `row ${i}`);
        assert.equal(await lane.locator(".sc-mark.lit").getAttribute("id"), await ink.nth(i).getAttribute("id"));
        const a = all[i];
        if (a.value.case !== "entity") throw new Error("Expected entity annotation");
        const label = (await ink.nth(i).getAttribute("aria-label")) ?? "";
        assert.ok(label.includes(`bytes ${a.spans[0].start} to ${a.spans[0].end}`), label);
        assert.ok(label.includes(`${a.value.value.kind}, score ${a.probability?.toFixed(2)}`), label);
        assert.ok((await rows.nth(i).innerText()).includes(a.value.value.kind));
      };
      for (const target of [ink, rows]) {
        for (let i = 0; i < all.length; i++) {
          const item = target.nth(i);
          await item.evaluate((m) => m.scrollIntoView({ block: "center" }));
          if (touch) {
            const b = await item.boundingBox();
            if (!b) throw new Error("Missing item");
            await page.touchscreen.tap(b.x + Math.min(50, b.width / 2), b.y + b.height / 2);
          } else await item.hover();
          await selected(i);
        }
      }
      await table.locator("..").focus();
      for (let i = 0; i < all.length; i++) {
        await page.keyboard.press(i ? "ArrowDown" : "Home");
        await selected(i);
      }
      await graph.locator(".sc-score").focus();
      await page.keyboard.press("Escape");
      await page.keyboard.press("Home");
      const k = Number(await lane.getAttribute("data-lane"));
      for (let i = 0; i < k; i++) await page.keyboard.press("ArrowDown");
      for (let i = 0; i < all.length; i++) {
        await page.keyboard.press(i ? "ArrowRight" : "Home");
        await selected(i);
      }
      // Adjacent names with a single separator stay in one row.
      await boxes(graph).fill("London Paris Rome York Leeds.");
      const next = await graphRun(page, graph);
      const names = layer(next.complete.typed, "turbo:entities");
      assert.equal(names.length, 5);
      assert.equal(await ink.count(), 5);
      assert.deepEqual(await ink.evaluateAll((ms) => ms.map((m) => (m as HTMLElement).style.getPropertyValue("--row"))), Array(5).fill("0"));
      for (let i = 0; i < names.length; i++) {
        const m = ink.nth(i);
        await m.evaluate((el) => el.scrollIntoView({ block: "center" }));
        const b = await m.boundingBox();
        if (!b) throw new Error("Missing adjacent name");
        if (touch) await page.touchscreen.tap(b.x + b.width / 2, b.y + b.height / 2);
        else await m.hover();
        assert.equal(await lane.locator(".lit").getAttribute("id"), await m.getAttribute("id"));
      }
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
      await stack.close();
    }
  });
}

test("brat offsets count Unicode characters in the matching source file, and an empty file has no first line", { skip: !BUNDLES }, async () => {
  await onLesson(async (_page, { graph, export: exp }) => {
    const text = "東京🚃. I saw London. Café in New York.";
    await boxes(graph).fill(text);
    await run(graph);
    await exp.locator("select").selectOption("brat");
    await run(exp, ".fc-card");
    const ann = dec.decode((await downloaded(exp.locator("button.fc-save"))).bytes);
    assert.ok(ann.includes("location 11 17\tLondon"), ann);
    assert.ok(ann.includes("location 27 35\tNew York"), ann);
    const source = await downloaded(exp.locator("button.fc-source"));
    assert.equal(source.name, "journey.txt");
    assert.equal(dec.decode(source.bytes), text);
    await boxes(graph).fill("A passing day.");
    await run(graph);
    await run(exp, ".fc-card");
    assert.equal(await exp.locator(".fc-line").count(), 0);
    assert.equal(dec.decode((await downloaded(exp.locator("button.fc-source"))).bytes), "A passing day.");
  });
});
