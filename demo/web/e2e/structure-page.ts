// What the browser tests of the lesson "Document structure" share
// (learn-structure.test.ts and learn-structure-picture.test.ts hold the
// first block on the runner's own server, since it needs no model;
// learn-structure-search.test.ts holds the second one and
// learn-structure-numbers.test.ts the lesson's numbers on the real
// model): the lesson's text and the page it reads, the lesson opened
// afresh for each test, the parts of the two figures read as they are
// shown, and the server asked without the page, so that a test can hold
// the one to the other. What any lesson's tests share is in
// lesson-page.ts.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as nodeTest from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { GRPCInferenceService } from "../src/gen/open_inference_grpc_pb.js";
import { AnalysisService, type DocumentWindowResponse } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import { annotationsOf, spanOf, typedOf } from "../src/learn/analysis.js";
import { floatsOf, formsRequest } from "../src/learn/book.js";
import { lessonText, open, openLesson, type Opened } from "./lesson-page.js";
import { Stack } from "./stack.js";

export const PATH = "/learn/structure/blocks-and-tables";
export const LESSON = lessonText(PATH);
/** The model the lesson's cosines are written for, and the sample text both blocks read. */
export const MODEL = "potion-base-8M";
export const SAMPLE = "around_the_world.md";
/** The page as the first block sends it: the sample text without the line break at its end. */
export const PAGE = new TextDecoder().decode(readFileSync(`demo/static/samples/texts/${SAMPLE}`)).replace(/\n+$/, "");
export const [ANALYZE, WINDOW, INFER] = ["turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive", "turbo.result.v1.AnalysisService/InspectDocumentWindow", "inference.GRPCInferenceService/ModelInfer"];
/** The step the first block names. */
export const STEP = "turbo-structure:blocks";
/** The number of the lesson's line, `two shirts`, among the blocks of the page, and the path to it from the whole page. */
export const SHIRTS = 49;
export const WAY = [0, 42, 44, 45, 47, 48, 49];

/** The lesson's blocks: a page and its blocks, and the search in it. */
export interface Blocks {
  blocks: Locator;
  context: Locator;
}

/** A browser, a page of `o` and the lesson at `base` opened on it; the page records no error by the end of `body` but those that `known` matches. */
export async function onLesson(base: string, o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>, known?: RegExp): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, base, PATH, 2);
    await body(page, { blocks: find("blocks"), context: find("context") });
    assert.deepEqual(errors.filter((e) => !known?.test(e)), []);
  } finally {
    await browser.close();
  }
}

/** The stack a test file with real models shares: started by the first test that asks, closed when the file's tests end. */
let shared: { models: string; stack: Promise<Stack> } | null = null;
// `after` is node:test's own; the type file the tests share names `test` only.
(nodeTest as unknown as { after(fn: () => Promise<void>): void }).after(async () => {
  if (shared) await (await shared.stack).close();
});

export function stackFor(models: string[]): Promise<Stack> {
  const key = models.join(" ");
  if (shared && shared.models !== key) throw new Error(`this file's tests ask for two sets of models: ${shared.models} and ${key}`);
  shared ??= { models: key, stack: Stack.start({ models }) };
  return shared.stack;
}

/** The line under a figure that reads a card, a passage or a row of a table. */
export const reading = (block: Locator): Locator => block.locator(".turbo-stage p.vt-reads");
export const read = async (block: Locator): Promise<string> => (await reading(block).textContent()) ?? "";
/** The line over a figure: what came back. */
export const noteOf = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer p.turbo-note").first().textContent()) ?? "";

/** Block `i` in the picture: its card and the words on it, without the blocks in front of it. */
export const card = (block: Locator, i: number): Locator => block.locator(`.pl-block[data-block="${i}"]`);
/** The blocks whose cards have the class `cls`: `on` for the one that is read and all it is in, `top` for itself, `name` for the headings and paragraphs that name them. */
export const cards = (block: Locator, cls = "on"): Promise<number[]> =>
  block.locator(`.pl-block.${cls}`).evaluateAll((all) => all.map((c) => Number(c.getAttribute("data-block"))).sort((a, b) => a - b));
/** The slider that turns the page. */
export const turner = (block: Locator): Locator => block.locator(".pl-turn input");
/** Whether the page is seen from the front: its sheet is as wide as it is high in the page's own units, and not slanted. */
export const front = (block: Locator): Promise<boolean> =>
  block.locator(".pl-sheet").evaluate((s) => {
    const m = (s as SVGGraphicsElement).getScreenCTM();
    if (!m) throw new Error("the page is not drawn");
    return Math.abs(m.b) < 1e-4 && Math.abs(m.a - m.d) < 1e-4;
  });

/** The levels of the picture whose cards have come off the page: those that show an outline. */
export const off = (block: Locator): Promise<number[]> =>
  block.locator(".pl-level").evaluateAll((all) => all.flatMap((g) => (Number(getComputedStyle(g).getPropertyValue("--card")) > 0.99 && g.getAttribute("data-level") !== "0" ? [Number(g.getAttribute("data-level"))] : [])));

/** The words of the picture's cards in the order they are drawn, each with the number of its block. */
export const cardWords = (block: Locator): Promise<[number, string][]> =>
  block.locator(".pl-block > .pl-words").evaluateAll((all) => all.map((t) => [Number(t.parentElement?.getAttribute("data-block")), t.textContent ?? ""] as [number, string]));

/**
 * Walks the table in `box` from its end up by the keys, `most` rows: the
 * least room between its headings, which stay over the rows, and the row
 * walked to, and how far the headings begin under the top of the box
 * once it has scrolled, in px. The rows share their borders, so headings
 * at 0 are drawn half a pixel lower, and the row that is scrolled away
 * shows over them.
 */
export async function underHeadings(page: Page, box: Locator, most: number): Promise<{ least: number; over: number }> {
  await box.focus();
  let [least, over] = [Infinity, -Infinity];
  for (const key of ["End", ...Array<string>(most).fill("ArrowUp")]) {
    await page.keyboard.press(key);
    const [room, above] = await box.evaluate((b) => {
      const top = (what: string): DOMRect => {
        const e = b.querySelector(what);
        if (!e) throw new Error(`the table has no ${what}`);
        return e.getBoundingClientRect();
      };
      return [top("tr.lit").top - top("thead").bottom, b.scrollTop > 0 ? top("thead").top - b.getBoundingClientRect().top : -Infinity];
    });
    [least, over] = [Math.min(least, room), Math.max(over, above)];
  }
  await page.keyboard.press("Escape");
  return { least, over };
}

/** A row of the list of passages, or "gap" for the places it leaves out. */
export interface Passage {
  place: number;
  /** What stands in front of the passage, each part with its ` > `; "" while nothing does. */
  around: string;
  text: string;
  cosine: string;
  /** Whether it is the passage the story follows. */
  followed: boolean;
}
export const ranking = (block: Locator): Promise<(Passage | "gap")[]> =>
  block.locator(".cx-list tbody tr").evaluateAll((rows) =>
    rows.map((r) => {
      if (r.classList.contains("cx-gap")) return "gap" as const;
      const text = (cls: string): string => r.querySelector(cls)?.textContent ?? "";
      return { place: Number(text(".cx-place")), around: text(".cx-around"), text: text(".cx-own"), cosine: text(".cx-score > span"), followed: r.classList.contains("cx-followed") };
    }),
  );

/** A block of the structure layer, as the server sends it. */
export interface Block {
  kind: string;
  parent: number | undefined;
  depth: number;
  start: number;
  end: number;
}

/** The server asked without the page. */
export interface Direct {
  /** The blocks of a page of Markdown, and the graph that has them. */
  blocks(text: string): Promise<{ blocks: Block[]; graph: Uint8Array }>;
  /** The first window of a graph. */
  window(graph: Uint8Array): Promise<DocumentWindowResponse>;
  vectors(texts: readonly string[]): Promise<Float32Array[]>;
}

export function direct(base: string): Direct {
  const transport = createConnectTransport({ baseUrl: base, useBinaryFormat: true });
  const [analysis, inference] = [createClient(AnalysisService, transport), createClient(GRPCInferenceService, transport)];
  return {
    async blocks(text) {
      let complete = null;
      for await (const event of analysis.analyzeDocumentProgressive({ docId: "lesson", text, steps: [STEP], typedResult: { offsets: OffsetMode.UTF8 } })) if (event.event.case === "complete") complete = event;
      if (complete?.event.case !== "complete") throw new Error("the stream ended without its final answer");
      const blocks = annotationsOf(typedOf(complete), "turbo:structure").map((a): Block => {
        if (a.value.case !== "structure") throw new Error("the structure layer has an annotation of another kind");
        const { kind, parentIndex, depth } = a.value.value;
        return { kind, parent: parentIndex, depth, ...spanOf(a) };
      });
      return { blocks, graph: complete.event.value.graph };
    },
    window: (graph) => analysis.inspectDocumentWindow({ graph, view: 0, offsets: OffsetMode.UTF8, filterLayers: ["turbo:structure"] }),
    async vectors(texts) {
      const request = formsRequest(MODEL, texts);
      request.outputs = [];
      return floatsOf(await inference.modelInfer(request), texts.length);
    },
  };
}

/** The bytes `start..end` of `text` as text. */
export const cut = (text: string, start: number, end: number): string => new TextDecoder().decode(new TextEncoder().encode(text).subarray(start, end));

/** The numbers of the blocks around block `at` and `at` itself, the outermost first. */
export function wayTo(blocks: readonly Block[], at: number): number[] {
  const way = [at];
  for (let b = blocks[at].parent; b !== undefined; b = blocks[b].parent) way.unshift(b);
  return way;
}
