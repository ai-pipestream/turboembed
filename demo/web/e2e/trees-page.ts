// What the browser tests of the lesson "Dependency parsing" share. Its
// parser is 574.0 MiB with a licence to agree to, so
// learn-parse.test.ts and learn-triples.test.ts serve the small test
// model that has the same head (testdata/tiny-bert-heads-bundle). Its
// trees mean nothing. They hold the table to those trees, and the
// pictures to the trees that the lesson's own parser gives
// (test/treefixture.ts), put into the server's answers on their way to
// the page. learn-parse-numbers.test.ts holds these trees, and what the
// lesson says of them, to the parser itself. What any lesson's tests
// share is in lesson-page.ts.

import assert from "node:assert/strict";
import * as nodeTest from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalysisService } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode, type TypedDocumentResult } from "../src/gen/turbo_typed_annotations_pb.js";
import { annotationsOf, spanOf, typedOf } from "../src/learn/analysis.js";
import { changed, lessonText, open, openLesson, type Opened } from "./lesson-page.js";
import { Stack, type StackOptions } from "./stack.js";
import type { Written } from "../test/treefixture.js";

export const PATH = "/learn/syntax/dependency-parsing";
export const LESSON = lessonText(PATH);
export const ANALYZE = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";
export const STEPS = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-tagger:dependencies"];
/** The parser that the lesson's trees come from. */
export const MODEL = "turbo-en-ewt-deps-modernbert-base-lora16-1";
/** The small model, and the name a server gives it: its folder's. */
export const NAME = "tiny-bert-heads-bundle";
export const SMALL = `bundle=testdata/${NAME},device=${process.env.TURBO_E2E_DEVICE ?? "0"},sessions=1`;

/** The lesson's blocks, in order. */
export interface Blocks {
  detective: Locator;
  telescope: Locator;
  story: Locator;
  old: Locator;
}

/** A browser, a page of `o` and the lesson at `base` opened on it; the page records no error by the end of `body`. */
export async function onLesson(base: string, o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, base, PATH, 4);
    await body(page, { detective: find("parse"), telescope: find("parse", 1), story: find("triples"), old: find("parse", 2) });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** The stack that a test file shares: started by the first test that asks, closed when the file's tests end. */
let shared: Promise<Stack> | null = null;
// `after` is node:test's own; the type file the tests share names `test` only.
(nodeTest as unknown as { after(fn: () => Promise<void>): void }).after(async () => {
  await (await shared)?.close();
});
export const stackOf = (o: StackOptions): Promise<Stack> => (shared ??= Stack.start(o));

/** The text of the `n`th block of the lesson, from 0, as it is sent: its lines joined. */
export const textOf = (n: number): string => (LESSON.runs[n].lines.get("text") ?? []).join("\n");

/** Gives each of `sentences` its own arcs in every answer the page gets, and takes out the parts of speech, which the lesson's parser does not give. */
export async function withTrees(page: Page, sentences: readonly Written[]): Promise<void> {
  const known = new Map(sentences);
  await changed(page, (typed) => {
    const words = annotationsOf(typed, "turbo:tokens").map(spanOf);
    const arcs = new Map(annotationsOf(typed, "turbo:dependencies").flatMap((a) => (a.value.case === "dependency" ? [[a.value.value.targetIndex, a.value.value] as const] : [])));
    for (const s of annotationsOf(typed, "turbo:sentences").map(spanOf)) {
      const text = typed.rawText.slice(s.start, s.end).trim();
      const its = words.flatMap((w, i) => (s.start <= w.start && w.end <= s.end ? [i] : []));
      const tree = known.get(text)?.split(" ");
      if (tree?.length !== its.length) throw new Error(`no tree is known for the ${its.length} words of: ${text}`);
      tree.forEach((written, k) => {
        const [head, relation] = written.split("/");
        const arc = arcs.get(its[k]);
        if (!arc) throw new Error(`the answer has no arc for word ${k + 1} of: ${text}`);
        arc.headIndex = head === "0" ? undefined : its[Number(head) - 1];
        arc.relation = relation;
      });
    }
    typed.layers = typed.layers.filter((l) => l.id !== "turbo:pos");
  });
}

/** A word as the server answers it: its sentence from 0, its number in the text from 0, its head's, and its relation. */
export interface Arc {
  sentence: number;
  word: number;
  written: string;
  tag: string;
  head: number | null;
  relation: string;
}

/** What the server at `base` answers for `text` without the page. */
export async function parsed(base: string, model: string, text: string, steps: string[] = STEPS): Promise<Arc[]> {
  const analysis = createClient(AnalysisService, createConnectTransport({ baseUrl: base, useBinaryFormat: true }));
  let typed: TypedDocumentResult | null = null;
  for await (const event of analysis.analyzeDocumentProgressive({ docId: "lesson", text, steps, model, typedResult: { offsets: OffsetMode.UTF16 } })) if (event.event.case === "complete") typed = typedOf(event);
  if (!typed) throw new Error("the stream ended without its final answer");
  const { rawText, layers } = typed;
  const sentences = annotationsOf(typed, "turbo:sentences").map(spanOf);
  const tags = new Map((layers.find((l) => l.id === "turbo:pos")?.annotations ?? []).flatMap((a) => (a.value.case === "posTag" ? [[a.value.value.targetIndex, a.value.value.tag] as const] : [])));
  const arcs = new Map(annotationsOf(typed, "turbo:dependencies").flatMap((a) => (a.value.case === "dependency" ? [[a.value.value.targetIndex, a.value.value] as const] : [])));
  return annotationsOf(typed, "turbo:tokens").map(spanOf).map(({ start, end }, word) => {
    const arc = arcs.get(word);
    if (!arc) throw new Error(`no arc for word ${word + 1}`);
    return { sentence: sentences.findIndex((s) => s.start <= start && end <= s.end), word, written: rawText.slice(start, end), tag: tags.get(word) ?? "", head: arc.headIndex ?? null, relation: arc.relation };
  });
}

/** The arcs of the words of an answer as test/treefixture.ts writes them, one text for each sentence. */
export function written(arcs: readonly Arc[]): string[] {
  const out: string[] = [];
  for (const { sentence, head, relation } of arcs) {
    const first = arcs.findIndex((a) => a.sentence === sentence);
    out[sentence] = [out[sentence], `${head === null ? 0 : head - first + 1}/${relation}`].filter(Boolean).join(" ");
  }
  return out;
}

/** The picture of a drawn block, the line under it, and the table with its rows. */
export const picture = (block: Locator): Locator => block.locator(".turbo-answer :is(.dp-picture, .svo-picture)");
export const reading = (block: Locator): Locator => block.locator(".turbo-answer .turbo-pointed:not([aria-hidden])");
export const read = async (block: Locator): Promise<string> => (await reading(block).textContent()) ?? "";
export const rowsOf = (block: Locator): Locator => block.locator(".turbo-answer table tbody tr");
export const tableBox = (block: Locator): Locator => block.locator(".turbo-answer .st-scroll");

/** Which of all the parts `what` of the picture can be seen now, by their places among them. */
export const seen = (block: Locator, what: string): Promise<number[]> => picture(block).locator(what).evaluateAll((all) => all.flatMap((e, i) => (getComputedStyle(e).visibility === "visible" ? [i] : [])));
