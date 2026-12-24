// What the browser tests of the lesson "Stemming, lemmas and stopwords"
// share. learn-stems.test.ts and learn-stems-picture.test.ts hold its
// first four blocks on the runner's own server, since a stemmer needs no
// model. learn-lemmas.test.ts holds the last block on the small test
// model that has the same heads, and learn-lemmas-numbers.test.ts what
// the lesson says of it on the real one. Here are the lesson's text, the
// lesson opened afresh for each test, and the server asked without the
// page, so that a test can hold the one to the other. What any lesson's
// tests share is in lesson-page.ts.

import assert from "node:assert/strict";
import * as nodeTest from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalysisService } from "../src/gen/turbo_analysis_pb.js";
import { QueryTermFormProto } from "../src/gen/turbo_analyze_query_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import { annotationsOf, spanOf, typedOf } from "../src/learn/analysis.js";
import { lessonText, open, openLesson, type Opened } from "./lesson-page.js";
import { Stack, type StackOptions } from "./stack.js";

export const PATH = "/learn/text/stems-lemmas-stopwords";
export const LESSON = lessonText(PATH);
export const [QUERY, ANALYZE] = ["turbo.result.v1.AnalysisService/AnalyzeQuery", "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive"];
/** The model the lesson's lemmas are written for, and the small one with the same heads and meaningless answers. */
export const MODEL = "turbo-en-ewt-syntax-modernbert-base-1";
export const SMALL = `bundle=testdata/tiny-bert-heads-bundle,device=${process.env.TURBO_E2E_DEVICE ?? "0"},sessions=1`;

/** The lesson's blocks: the four that stem a text, in order, and the one with a model. */
export interface Blocks {
  english: Locator;
  french: Locator;
  finnish: Locator;
  hamlet: Locator;
  lemmas: Locator;
}

/** A browser, a page of `o` and the lesson at `base` opened on it; the page records no error by the end of `body` but those that `known` matches. */
export async function onLesson(base: string, o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>, known?: RegExp): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, base, PATH, 5);
    await body(page, { english: find("stems"), french: find("stems", 1), finnish: find("stems", 2), hamlet: find("stems", 3), lemmas: find("lemmas") });
    assert.deepEqual(errors.filter((e) => !known?.test(e)), []);
  } finally {
    await browser.close();
  }
}

/** The stack a test file with a model of its own shares: started by the first test that asks, closed when the file's tests end. */
let shared: Promise<Stack> | null = null;
// `after` is node:test's own; the type file the tests share names `test` only.
(nodeTest as unknown as { after(fn: () => Promise<void>): void }).after(async () => {
  await (await shared)?.close();
});
export const stackOf = (o: StackOptions): Promise<Stack> => (shared ??= Stack.start(o));

/** The picture of a drawn block, the line under it, and the rows of its table without the last one, which has the stopwords. */
export const picture = (block: Locator): Locator => block.locator(".turbo-answer .st-picture");
export const reading = (block: Locator): Locator => block.locator(".turbo-answer .turbo-pointed:not([aria-hidden])");
export const read = async (block: Locator): Promise<string> => (await reading(block).textContent()) ?? "";
export const rowsOf = (block: Locator): Locator => block.locator(".turbo-answer table tbody tr");
export const tableBox = (block: Locator): Locator => block.locator(".turbo-answer .st-scroll");

/** The words of the text that have the class `cls`, by their number: `lit` or `main`. */
export const marked = (block: Locator, cls: string): Promise<number[]> => picture(block).locator(`.st-text .st-w.${cls}`).evaluateAll((all) => all.map((w) => Number(w.getAttribute("data-word"))));

/** Whether `what`, a part of the picture, can be seen now. */
export const seen = (block: Locator, what: string): Promise<boolean> => picture(block).locator(what).first().evaluate((e) => getComputedStyle(e).visibility === "visible");

/** The first letters of a word on the page: the number of the word they belong to, their corner and how high they are. */
export interface Letters {
  of: string;
  left: number;
  top: number;
  high: number;
}

/** Where the first letters of each `what` of the picture are now, without the padding round them. */
export const letters = (block: Locator, what: string): Promise<Letters[]> =>
  picture(block)
    .locator(what)
    .evaluateAll((all) =>
      all.map((e) => {
        const range = document.createRange();
        range.selectNodeContents(e.firstElementChild ?? e);
        const { left, top, height } = range.getBoundingClientRect();
        return { of: e.closest("[data-word]")?.getAttribute("data-word") ?? "", left, top, high: height };
      }),
    );

/** How far, at most, each of `all` is from the one of `there` at the same place in the list. */
export function far(all: readonly Letters[], there: readonly Letters[]): number {
  assert.deepEqual([all.map((l) => l.of), all.length > 0], [there.map((l) => l.of), true], "the same words, and one at least");
  return Math.max(...all.map((l, i) => Math.hypot(l.left - there[i].left, l.top - there[i].top)));
}

/**
 * Takes the step into the next frame and holds its move where each piece
 * sets off. Both happen in one go, so it does not matter how fast the
 * machine is. `arrive` puts each piece where its move ends.
 */
export const setOff = (block: Locator): Promise<void> => hold(block, true, 0);
export const arrive = (block: Locator): Promise<void> => hold(block, false, 1);
const hold = (block: Locator, step: boolean, share: number): Promise<void> =>
  block.evaluate(
    (b, [step, share]) => {
      if (step) b.querySelector<HTMLButtonElement>(".turbo-step")?.click();
      for (const move of b.querySelector(".st-picture")?.getAnimations({ subtree: true }) ?? []) {
        const { delay = 0, duration = 0 } = move.effect?.getComputedTiming() ?? {};
        move.pause();
        move.currentTime = delay + Number(duration) * share;
      }
    },
    [step, share] as const,
  );

/** Waits until a move that runs has ended and taken `copies`, the parts that are there for it alone, with it. */
export async function movedOut(block: Locator, copies: string): Promise<void> {
  const there = await picture(block).elementHandle();
  await block.page().waitForFunction(([p, what]) => !(p as Element).querySelector(what as string), [there, copies] as const, { timeout: 30_000 });
}

/** A word of a text, as `AnalyzeQuery` answers it. */
export interface Stemmed {
  written: string;
  folded: string;
  stem: string;
  stop: boolean;
}

/** A word of a text, as the six steps of the last block answer it. */
export interface Tagged {
  written: string;
  stop: boolean;
  tag: string;
  stem: string;
  lemma: string;
}

/** The server asked without the page. */
export interface Direct {
  words(text: string, language: string): Promise<Stemmed[]>;
  tagged(model: string, text: string): Promise<Tagged[]>;
}

export function direct(base: string): Direct {
  const analysis = createClient(AnalysisService, createConnectTransport({ baseUrl: base, useBinaryFormat: true }));
  return {
    async words(query, language) {
      const profile = (field: string, termForm: QueryTermFormProto) => ({ field, language, termForm });
      const answer = await analysis.analyzeQuery({ query, fieldProfiles: [profile("a", QueryTermFormProto.QUERY_TERM_FORM_FOLDED), profile("b", QueryTermFormProto.QUERY_TERM_FORM_STEM)] });
      const [folded, stems] = ["a", "b"].map((name) => answer.fields.find((f) => f.field === name)?.bm25Terms ?? []);
      return stems.map((t, i) => ({ written: t.surface, folded: folded[i].term, stem: t.term, stop: t.isStopword }));
    },
    async tagged(model, text) {
      const steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-stopword:bundled", "turbo-stem:stemmer", "turbo-tagger:pos", "turbo-tagger:lemmas"];
      let complete = null;
      for await (const event of analysis.analyzeDocumentProgressive({ docId: "lesson", text, steps, model, typedResult: { offsets: OffsetMode.UTF16 } })) if (event.event.case === "complete") complete = event;
      if (complete?.event.case !== "complete") throw new Error("the stream ended without its final answer");
      const typed = typedOf(complete);
      const at = <T>(layer: string, value: (v: { case?: string; value?: unknown }) => T): Map<number, T> => new Map(annotationsOf(typed, layer).map((a) => [spanOf(a).start, value(a.value)]));
      const text1 = (key: string) => (v: { value?: unknown }): string => String((v.value as Record<string, unknown>)[key]);
      const [stops, stems, tags, lemmas] = [at("turbo:stopwords", (v) => text1("isStopword")(v) === "true"), at("turbo:stems", text1("stem")), at("turbo:pos", text1("tag")), at("turbo:lemmas", text1("lemma"))];
      return annotationsOf(typed, "turbo:tokens").map((t) => {
        const { start, end } = spanOf(t);
        const written = typed.rawText.slice(start, end);
        return { written, stop: stops.get(start) ?? false, tag: tags.get(start) ?? "", stem: stems.get(start) ?? written, lemma: lemmas.get(start) ?? written };
      });
    },
  };
}
