// YAKE needs no weights. Use a separately supplied model for the comparison.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, open, openLesson, run, shownCommand, typedCommand, widths } from "./lesson-page.js";

const path = "/learn/retrieval/keywords-and-sparse";
const local = process.env.TURBO_E2E_SPARSE_URL;

for (const [width, height] of [[1280, 800], [390, 844]]) {
  const touch = width === 390;
  const opts = { width, height, touch, colorScheme: touch ? "dark" as const : "light" as const };
  test(`the keywords run without a sparse model at ${width}`, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, opts, errors);
      const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 2);
      const block = find("salience");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const off = find("salience", 1);
      assert.equal(await off.getAttribute("data-turbo-live"), "off");
      assert.match(await off.innerText(), /local OpenSearch sparse model/);
      assert.ok(await off.locator("img").evaluate((img) => (img as HTMLImageElement).naturalWidth > 0));
      await run(block, ".salience");
      const rows = block.locator("tbody tr");
      assert.equal(await rows.count(), 7);
      assert.deepEqual(await rows.last().locator("th,td").allTextContents(), ["river", "0.0000"]);
      const region = block.getByRole("region", { name: "YAKE in reading order" });
      await region.focus();
      await region.press("ArrowDown");
      await region.press("ArrowDown");
      assert.equal(await block.locator("mark").innerText(), "station");
      await boxes(block).fill("🚆 The express train left the station at noon. A second train waited at the station. The express train crossed the river.");
      await run(block, ".salience");
      const station = rows.filter({ hasText: "station" }).last();
      if (touch) await station.tap(); else await station.hover();
      assert.equal(await block.locator("mark").innerText(), "station");
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner);
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });

  test(`the local model adds 162 terms and the river counts the words in three chunks at ${width}`, { skip: !local }, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, opts, errors);
      const find = await openLesson(page, local!, path, 2);
      const block = find("salience", 1);
      const analyze = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      const project = calls(page, "turbo.result.v1.AnalysisService/ProjectChunks");
      await run(block, ".salience");
      assert.deepEqual([analyze.count(), project.count()], [1, 1]);
      assert.match(await block.innerText(), /173 terms, 162 added/);
      const rows = block.locator("table").first().locator("tbody tr");
      assert.equal(await rows.count(), 12);
      assert.deepEqual(await rows.nth(2).locator("th,td").allTextContents(), ["3345", "1.6304", "train", "3"]);
      if (touch) await rows.nth(2).tap(); else await rows.nth(2).hover();
      assert.deepEqual(await block.locator("mark").allTextContents(), ["train", "train", "train"]);
      if (touch) await rows.nth(5).tap(); else await rows.nth(5).hover();
      assert.equal(await block.locator("mark").count(), 0);
      assert.match(await block.locator(".turbo-pointed").first().textContent() ?? "", /no source span/);
      const colors = await block.locator("path.stream").evaluateAll((paths) => paths.map((p) => getComputedStyle(p).fill));
      assert.equal(new Set(colors).size, 8);
      await block.locator("button.swatch").filter({ hasText: "express" }).click();
      assert.match(await block.locator(".figure .info").innerText(), /chunks 1, 3/);
      const command = await shownCommand(block);
      assert.match(command, /--model 'opensearch-neural-sparse-encoding-v1'/);
      const grpc = process.env.TURBO_MANUAL_SPARSE_SERVER;
      if (grpc) {
        const result = await typedCommand(command, "salience", grpc, process.env.TURBO_E2E_BIN!);
        assert.match(result, /3345  1.6304  train  3/);
        assert.match(result, /5485  1.3319  \[added\]  0/);
      }
      await boxes(block).fill("東京駅と汽車 時間 駅。");
      await run(block, ".salience");
      const unknown = rows.filter({ hasText: "[UNK]" });
      assert.deepEqual(await unknown.locator("th,td").allTextContents(), ["100", "0.8348", "[UNK]", "4"]);
      if (touch) await unknown.tap(); else await unknown.hover();
      const marked = await block.locator("mark").allTextContents();
      assert.equal(marked.length, 4);
      assert.ok(new Set(marked).size > 1);
      await boxes(block).fill("a".repeat(70) + " train. The express train left the station. The river was high.");
      await run(block, ".salience");
      assert.equal(await block.locator(".stream-name").filter({ hasText: "a".repeat(70) }).count(), 0);
      assert.equal(await block.locator(".swatch").filter({ hasText: "a".repeat(70) }).count(), 1);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, String(wide));
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });
}
