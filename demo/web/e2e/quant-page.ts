// What the two real-model browser tests of the lesson "Quantization"
// share (learn-quantization-figures.test.ts holds how its two figures
// behave, learn-quantization-numbers.test.ts holds its numbers): the
// lesson's text, one stack for each test file, the lesson opened afresh
// on it for each test, the parts of the figures read as the page shows
// them, and the server asked without the page, so that a number can be
// worked out a second time. The test files name the bundle
// (`${BUNDLES}/...`) and skip without the folder; this file only reads
// what it is given. What any lesson's tests share is in lesson-page.ts.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as nodeTest from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { GRPCInferenceService } from "../src/gen/open_inference_grpc_pb.js";
import { AnalysisService } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import { annotationsOf, typedOf } from "../src/learn/analysis.js";
import { batches, floatsOf, formsOf, formsRequest, MOST_TEXTS } from "../src/learn/book.js";
import type { Forms, Ranges } from "../src/viz/codes.js";
import { oneLine } from "../src/viz/recallstory.js";
import { lessonText, open, openLesson, type Opened } from "./lesson-page.js";
import { Stack } from "./stack.js";

export const PATH = "/learn/vectors/quantization";
export const LESSON = lessonText(PATH);
/** The model and the sample text the lesson's numbers are written for. */
export const MODEL = "potion-base-8M";
export const ALICE = "alice_in_wonderland.txt";
export const PRIDE = "pride_and_prejudice.txt";
/** The files of the workbench's sample texts. */
export const SAMPLES = (JSON.parse(new TextDecoder().decode(readFileSync("demo/static/samples/catalog.json"))) as { file: string }[]).map((s) => s.file);
/** The queries of the first block and the text of the second, as the lesson sets them. */
export const QUERIES = LESSON.runs[0].lines.get("query") ?? [];
export const TEXT = (LESSON.runs[1].lines.get("text") ?? [])[0];
export const INFER = "inference.GRPCInferenceService/ModelInfer";
export const ANALYZE = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";

/** The lesson's blocks: the search with smaller vectors, and one vector quantized. */
export interface Blocks {
  recall: Locator;
  quantize: Locator;
}

/** The stack a test file shares: started by the first test that asks, closed when the file's tests end. The server keeps nothing from one call to the next. */
let shared: { models: string; stack: Promise<Stack> } | null = null;
// `after` is node:test's own; the type file the tests share names `test` only.
(nodeTest as unknown as { after(fn: () => Promise<void>): void }).after(async () => {
  if (shared) await (await shared.stack).close();
});

function stackFor(models: string[]): Promise<Stack> {
  const key = models.join(" ");
  if (shared && shared.models !== key) throw new Error(`this file's tests ask for two sets of models: ${shared.models} and ${key}`);
  shared ??= { models: key, stack: Stack.start({ models }) };
  return shared.stack;
}

/** The file's stack serving `models`, a browser, a page of `o` and the lesson opened on it afresh; the page records no error by the end of `body`. */
export async function onLesson(models: string[], o: Opened, body: (page: Page, blocks: Blocks, stack: Stack) => Promise<void>): Promise<void> {
  const stack = await stackFor(models);
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, stack.url, PATH, 2);
    await body(page, { recall: find("recall"), quantize: find("quantize") }, stack);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** A menu of a block, by its label: "Text", "Calibrate int8 on", or "Query" in the picture. */
export const menu = (block: Locator, label: string): Locator => block.locator("label.turbo-pick", { hasText: label }).locator("select");

/** The line over a block's answer: the text, the model and where the ranges come from. */
export const noteOf = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";

/** The line under a figure that reads a sentence or a dimension. */
export const reading = (block: Locator): Locator => block.locator(".turbo-stage p.vt-reads");

/** One of the four searches: its name, the bytes it reads, what it finds, and whether it is the one shown. */
export type Tab = [name: string, bytes: string, finds: string, shown: boolean];
export const tabs = (block: Locator): Promise<Tab[]> =>
  block.locator(".rc-tab").evaluateAll((all) => all.map((t) => [...["rc-name", "rc-size", "rc-found"].map((c) => (t.querySelector(`.${c}`)?.textContent ?? "").trim()), t.getAttribute("aria-selected") === "true"] as [string, string, string, boolean]));

/** A row of the list of results: the sentence's place by float32, whether it is one of the ten to find, the sentence and its score. */
export type Result = [place: number, wanted: boolean, sentence: string, score: string];
export const results = (block: Locator): Promise<Result[]> =>
  block.locator(".rc-list tbody tr").evaluateAll((rows) => rows.map((r) => {
      const [place, sentence, score] = [...r.children].map((c) => c.textContent ?? "");
      return [Number(place.replaceAll(",", "")), !r.querySelector(".rc-mark.rc-other"), sentence, score] as [number, boolean, string, string];
    }),
  );

/** Which rows of the list are set back, because the frame's search leaves them out. */
export const leftOut = (block: Locator): Promise<number[]> => block.locator(".rc-list tbody tr").evaluateAll((rows) => rows.flatMap((r, i) => (r.classList.contains("rc-out") ? [i] : [])));

/** The grid of places: how many there are, how many are shaded, and where each of the ten stands, 0 for one that is past the last place. */
export const places = (block: Locator): Promise<{ cells: number; shaded: number; at: number[] }> =>
  block.locator(".rc-places").evaluate((grid) => ({
    cells: grid.querySelectorAll(".rc-cell").length,
    shaded: grid.querySelectorAll(".rc-cell.in").length,
    at: [...grid.querySelectorAll<SVGGElement>(".rc-chip")].map((chip) => {
      if (chip.classList.contains("far")) return 0;
      const m = /translate\(([\d.]+)px(?:, ([\d.]+)px)?\)/.exec(chip.style.transform);
      return m ? Math.round(Number(m[2] ?? 0) / 16) * 10 + Math.round(Number(m[1]) / 16) + 1 : -1;
    }),
  }));

/** The squares of the cat: how many there are, and how many of each part have colour. */
export const cat = (block: Locator): Promise<Record<string, number>> =>
  block.locator(".rc-cat rect").evaluateAll((squares) => {
    const out: Record<string, number> = { all: squares.length, on: 0 };
    for (const s of squares) {
      if (!s.classList.contains("on")) continue;
      out.on += 1;
      const part = [...s.classList].filter((c) => c.startsWith("rc-"))[0].slice(3);
      out[part] = (out[part] ?? 0) + 1;
    }
    return out;
  });

/** Moves the Candidates slider to `n`. */
export const candidates = (block: Locator, n: number): Promise<void> =>
  block.locator(".rc-dial input").evaluate((input, value) => {
    (input as HTMLInputElement).value = String(value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  }, n);

/** The four numbers under the ruler: each form's name and size, its number and its remark; both are empty until the story has come to it. */
export const chips = (block: Locator): Promise<[string, string, string][]> =>
  block.locator(".qz-chip").evaluateAll((all) => all.map((c) => ["qz-chip-name", "qz-number", "qz-note"].map((k) => c.querySelector(`.${k}`)?.textContent ?? "") as [string, string, string]));

/** The dimension the ruler shows, by its title and as a screen reader has it. */
export const ruler = (block: Locator): Promise<{ title: string; now: number; text: string }> =>
  block.locator(".qz-view").evaluate((v) => ({ title: v.querySelector(".qz-title")?.textContent ?? "", now: Number(v.getAttribute("aria-valuenow")), text: v.getAttribute("aria-valuetext") ?? "" }));

/** The server asked without the page. */
export interface Direct {
  /** The sentences of a sample text, each on one line. */
  sentences(file: string): Promise<string[]>;
  vectors(texts: readonly string[]): Promise<Float32Array[]>;
  forms(texts: readonly string[], ranges: Ranges): Promise<Forms>;
}

export function direct(stack: Stack): Direct {
  const transport = createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true });
  const [analysis, inference] = [createClient(AnalysisService, transport), createClient(GRPCInferenceService, transport)];
  return {
    async sentences(file) {
      const text = new TextDecoder().decode(readFileSync(`demo/static/samples/texts/${file}`));
      let complete = null;
      for await (const event of analysis.analyzeDocumentProgressive({ docId: "lesson", text, steps: ["turbo-sentdetect:rules"], typedResult: { offsets: OffsetMode.UTF8 } }))
        if (event.event.case === "complete") complete = event;
      if (!complete) throw new Error("the stream ended without its final answer");
      return annotationsOf(typedOf(complete), "turbo:sentences").map((a) => (a.value.case === "sentence" ? oneLine(a.value.value.text) : ""));
    },
    async vectors(texts) {
      const out: Float32Array[] = [];
      for (const some of batches(texts, MOST_TEXTS)) {
        const request = formsRequest(MODEL, some);
        request.outputs = [];
        out.push(...floatsOf(await inference.modelInfer(request), some.length));
      }
      return out;
    },
    async forms(texts, ranges) {
      const out: Forms = { float32: [], int8: [], binary: [] };
      for (const some of batches(texts, MOST_TEXTS)) {
        const part = formsOf(await inference.modelInfer(formsRequest(MODEL, some, ranges)), some.length);
        out.float32.push(...part.float32);
        out.int8.push(...part.int8);
        out.binary.push(...part.binary);
      }
      return out;
    },
  };
}
