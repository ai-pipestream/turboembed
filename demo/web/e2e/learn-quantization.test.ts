// The lesson "Quantization" in a real browser against the runner's own
// server (scripts/e2e-web.sh). Its tiny test models are not the lesson's:
// both blocks name potion-base-8M, which the runner does not serve, so
// both are off with the reason, and the lesson's own words stay in their
// place. These tests hold the lesson's settings, how the page opens and
// how it shows an off block. How the two figures behave and the lesson's
// numbers need the real model, and are held in
// learn-quantization-figures.test.ts and learn-quantization-numbers.test.ts.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { boxes, lessonText, open, openLesson, outsideBlocks, widths, type Opened } from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const PATH = "/learn/vectors/quantization";
const LESSON = lessonText(PATH);

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onLesson(o: Opened, body: (page: Page, blocks: Locator[]) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, BASE, PATH, 2);
    await body(page, [find("recall"), find("quantize")]);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

test("both blocks use the same book, model and calibration, and the text that is quantized is the first query", () => {
  const [recall, quantize] = LESSON.runs;
  assert.deepEqual(LESSON.runs.map((r) => r.name), ["recall", "quantize"]);
  for (const block of [recall, quantize]) {
    assert.deepEqual(block.lines.get("sample"), ["alice_in_wonderland.txt"]);
    assert.deepEqual(block.lines.get("model"), ["potion-base-8M"]);
    assert.deepEqual(block.lines.get("calibrate"), ["100"]);
  }
  assert.deepEqual(recall.lines.get("candidates"), ["40"]);
  assert.deepEqual(recall.lines.get("query"), ["a cat that can disappear", "falling down a deep hole", "a very angry queen", "a caterpillar smoking a pipe", "who stole the tarts"]);
  assert.deepEqual(quantize.lines.get("text"), ["a cat that can disappear"]);
  // The two commands of the lesson pass the same settings.
  const [first, second] = LESSON.fences("Optional: run it from a terminal", "sh");
  for (const query of recall.lines.get("query") ?? []) assert.ok(first.includes(`--query '${query}'`), first);
  assert.ok(first.includes("--calibrate 100 --candidates 40") && second.includes("--calibrate 100 --text 'a cat that can disappear'"));
});

test("Alice's words about a cat without a grin are in the sample text", () => {
  LESSON.says(`"I've often seen a cat without a grin," Alice thinks, "but a grin without a cat!"`);
  const book = new TextDecoder().decode(readFileSync("demo/static/samples/texts/alice_in_wonderland.txt")).replace(/\s+/g, " ").replaceAll("’", "'");
  for (const words of ["I've often seen a cat without a grin", "but a grin without a cat!"]) assert.ok(book.includes(words), `the sample text does not say: ${words}`);
});

for (const [name, width, height] of [
  ["desktop", 1280, 800],
  ["phone", 390, 844],
] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the quantization lesson opens with its two run blocks set up, no error and no sideways scroll (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Quantization");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 2);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
        assert.deepEqual(await outsideBlocks(page), []);
      });
    });
  }
}

test("without the lesson's model each block is off with the reason, and shows its picture and the lesson's own words", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, blocks) => {
    for (const [k, block] of blocks.entries()) {
      assert.equal(await block.getAttribute("data-turbo-live"), "off");
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
      assert.equal(((await block.locator(".turbo-off").textContent()) ?? "").trim(), "Off: The server does not serve the embedding model potion-base-8M. Load it in the workbench's Models tab.");
      assert.equal(await boxes(block).count(), 0, "an off block has no box");
      assert.equal(await block.locator(".turbo-answer svg, .turbo-answer table, .turbo-answer .turbo-clock").count(), 0, "nothing is drawn");
      const fallback = block.locator(".turbo-fallback");
      assert.equal(await fallback.isVisible(), true, "the lesson's own words stay while the block is off");
      const shown = (await fallback.textContent()) ?? "";
      assert.ok(shown.includes(LESSON.captions[k]), shown);
    }
  });
});
