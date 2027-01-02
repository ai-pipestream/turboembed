// Run against a fresh turbo-kserve --learn. This test does not click
// buttons that change the catalog, train a model or create an index.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { choose, open } from "./lesson-page.js";

const base = process.env.TURBO_E2E_LEARN_URL ?? "";

// Only these blocks need another model or a GPU. Positions start at one.
const extra = new Map<string, number[]>([
  ["text/tokens-sentences-subwords", [2]],
  ["text/stems-lemmas-stopwords", [5]],
  ["vectors/embeddings-and-similarity", [4]],
  ["vectors/centroids", [3]],
  ["vectors/prompts-pooling-widths", [1]],
  ["devices/precision-and-devices", [3, 4]],
  ["chunking/single-pass-vectors", [1]],
  ["entities/three-ways", [2, 3]],
  ["syntax/dependency-parsing", [1, 2, 3, 4]],
  ["entities/relations", [1]],
  ["retrieval/keywords-and-sparse", [2]],
  ["retrieval/rerank-and-answers", [1]],
  ["models/train-static", [1]],
]);

test("the local lesson preset runs the comparison and offers the CPU exercises", { skip: !base }, async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    await page.goto(base + "/learn/");
    const paths = await page.locator('a[href^="/learn/"]').evaluateAll((links) =>
      [...new Set(links.map((link) => link.getAttribute("href")!.slice("/learn/".length)))]);
    assert.ok(paths.includes("start/first-call"));
    const seen = new Set<string>();
    for (const path of paths) {
      await page.goto(base + "/learn/" + path);
      await page.waitForFunction(() => [...document.querySelectorAll<HTMLElement>("figure[data-turbo-kind=run]")]
        .every((b) => b.dataset.turboLive === "on" || b.dataset.turboLive === "off"));
      await choose(page);
      const blocks = page.locator("figure[data-turbo-kind=run]");
      const off: number[] = [];
      for (let i = 0; i < await blocks.count(); i++) {
        if (await blocks.nth(i).locator("button.turbo-run").isDisabled()) off.push(i + 1);
      }
      assert.deepEqual(off, extra.get(path) ?? [], path);
      if (off.length) seen.add(path);
      if (path === "start/first-call") {
        assert.match(await page.locator("body").innerText(), /turbo-kserve -- --learn/);
        await blocks.first().locator("button.turbo-run").click();
        const matrix = await blocks.first().locator("table.turbo-matrix").innerText();
        assert.match(matrix, /0\.400/);
        assert.match(await blocks.first().locator(".turbo-where").innerText(), /^potion-base-8M answered on CPU/);
      }
    }
    assert.deepEqual(seen, new Set(extra.keys()));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
