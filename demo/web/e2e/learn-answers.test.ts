import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, lineBoxes, open, openLesson, press, run, shownCommand, typedCommand, widths } from "./lesson-page.js";

const path = "/learn/retrieval/rerank-and-answers";
const local = process.env.TURBO_E2E_ANSWERS_URL;

for (const [width, height] of [[1280, 800], [390, 844]]) {
  const touch = width === 390;
  const opts = { width, height, touch, colorScheme: touch ? "dark" as const : "light" as const };
  test(`without the models the answer remains readable at ${width}`, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, opts, errors);
      const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
      const block = find("answers");
      assert.ok(await block.locator("button.turbo-run").isDisabled());
      assert.match(await block.innerText(), /rerank|extractive-qa/);
      assert.ok(await block.locator("img").evaluate((img) => (img as HTMLImageElement).naturalWidth > 0));
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });

  test(`a highly ranked passage can leave the reader without an answer at ${width}`, { skip: !local }, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, opts, errors);
      const find = await openLesson(page, local!, path, 1);
      const block = find("answers");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const query = calls(page, "turbo.result.v1.AnalysisService/AnalyzeQuery");
      const rank = calls(page, "turbo.result.v1.AnalysisService/RerankAndHighlight");
      await run(block, ".qa-lesson");
      const region = block.getByRole("region", { name: "Reranked passages" });
      const rows = region.locator("tbody tr");
      assert.deepEqual(await rows.locator("th").allTextContents(), ["p2", "p1", "p3"]);
      assert.match(await block.innerText(), /Folded words: where was the red kite found/);
      assert.equal(await rows.first().locator("mark").innerText(), "under the footbridge");
      assert.ok(Math.abs(Number(await rows.nth(1).locator("td").last().innerText()) - .84891) < .001);
      assert.deepEqual(await rows.locator("strong").allTextContents(), ["Answer 24..44", "Abstained", "Abstained"]);
      if (touch) await rows.nth(1).tap();
      else { await region.focus(); await region.press("ArrowDown"); await region.press("ArrowDown"); }
      assert.match(await block.locator(".turbo-pointed").innerText(), /p1.*Abstained/);
      assert.ok(await region.evaluate((e) => e.scrollWidth <= e.clientWidth));
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner);
      const cli = await typedCommand(await shownCommand(block), "answers", process.env.TURBO_MANUAL_ANSWERS_SERVER!, process.env.TURBO_E2E_BIN!);
      assert.match(cli, /p2 +0\.999\d+ +24\.\.44 +under the footbridge/);
      await boxes(block).fill((await boxes(block).inputValue()).replace("Mina", "🚲 Mina"));
      await run(block, ".qa-lesson");
      assert.equal(await rows.first().locator("strong").innerText(), "Answer 26..46");
      await lineBoxes(block).fill("When was the red kite lost?");
      await run(block, ".qa-lesson");
      assert.equal(await rows.first().locator("mark").innerText(), "Tuesday");
      await lineBoxes(block).fill("x".repeat(49));
      await press(block);
      assert.match(await block.innerText(), /up to 48/);
      assert.equal(await rows.count(), 0);
      assert.deepEqual([query.count(), rank.count()], [3, 3]);
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });
}
