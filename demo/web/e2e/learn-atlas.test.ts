// Both levels come from the same graph. Zooming out is local.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, open, openLesson, press, run, status, widths } from "./lesson-page.js";
import { Stack } from "./stack.js";

const path = "/learn/chunking/levels-and-map";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";

test("a reader without Potion sees the static map, counts and matrix", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("atlas");
    assert.equal(await block.getAttribute("data-turbo-live"), "off");
    assert.match(await block.innerText(), /potion-base-8M/);
    assert.ok(await block.locator("img").evaluate((e) => (e as HTMLImageElement).naturalWidth > 0));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("twelve chunks and four sections, term occurrences and the original cosines", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/potion-base-8M,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const errors: string[] = [];
      const touch = width === 390;
      const page = await open(browser, { width, height, touch, colorScheme: touch ? "dark" : "light" }, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("atlas");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const analyze = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      const project = calls(page, "turbo.result.v1.AnalysisService/ProjectChunks");
      await run(block, ".atlas-result");
      const result = block.locator(".atlas-result");
      const buttons = result.locator(".atlas-choose button");
      assert.deepEqual(await buttons.allTextContents(), ["Level 0 (12 chunks)", "Level 1 (4 chunks)"]);
      assert.match(await status(block).innerText(), /3 calls/);
      assert.equal(await result.locator(".matrix rect.block").count(), 4);
      assert.equal(await result.locator(".dot").count(), 12);
      const labels = await result.locator("svg.viz text").evaluateAll((nodes) => nodes.map((e) => getComputedStyle(e).fontFamily));
      assert.deepEqual([...new Set(labels)], [await block.evaluate((e) => getComputedStyle(e).fontFamily)]);
      assert.equal(await result.locator(".frame").evaluate((e) => getComputedStyle(e).fill), "none");
      assert.ok(await result.locator("canvas").evaluate((e) => {
        const c = e as HTMLCanvasElement;
        const rgba = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
        const colours = new Set<number>();
        for (let i = 0; i < rgba.length; i += 4) colours.add(rgba[i]);
        return colours.size > 8;
      }));
      const ticks = await result.locator(".ticks.top span").evaluateAll((els) => els.map((e) => e.getBoundingClientRect().height));
      assert.equal(new Set(ticks).size, 1);
      if (!touch) {
        await result.locator(".frame").evaluate((e) => e.scrollIntoView({ block: "center", behavior: "instant" }));
        const covered = await result.locator(".dot").evaluateAll((dots) => dots.flatMap((dot, i) => {
          const b = dot.querySelector(".mark")!.getBoundingClientRect();
          const over = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2);
          return over?.closest(".dot") === dot ? [] : [i + 1];
        }));
        assert.deepEqual(covered, []);
      }
      const original = await boxes(block).inputValue();
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `${wide} > ${inner}`);
      const tenth = result.getByRole("button", { name: "Read chunk 10", exact: true });
      if (touch) await tenth.tap();
      else await tenth.press("Enter");
      assert.match(await result.locator(".info").first().innerText(), /Chunk 10 of 12.*Our train/);
      const dotInView = await result.locator(".lit .mark").evaluate((e) => {
        const pane = e.closest(".scroll")!.getBoundingClientRect();
        const dot = e.getBoundingClientRect();
        return dot.left >= pane.left && dot.right <= pane.right;
      });
      assert.ok(dotInView);
      if (touch) await buttons.nth(1).tap();
      else await buttons.nth(1).press("Enter");
      assert.equal(await result.locator(".dot").count(), 4);
      const train = result.locator(".legend button", { hasText: "train" });
      if (touch) await train.tap();
      else await train.press("Enter");
      assert.equal(await result.locator("mark.occ").count(), 8);
      assert.match(await result.locator(".info").nth(1).innerText(), /chunks 1, 4/);
      const plot = result.locator(".plot");
      if (touch) {
        const rect = await plot.boundingBox();
        if (!rect) throw new Error("The matrix is missing.");
        await plot.tap({ position: { x: rect.width * 7 / 8, y: rect.height / 8 } });
      } else {
        for (let i = 0; i < 3; i++) await plot.press("ArrowRight");
      }
      assert.match(await result.locator(".matrix .info").innerText(), /chunk 1 and chunk 4: cosine 0.876/);
      assert.deepEqual([analyze.count(), project.count()], [1, 2]);
      await boxes(block).fill("One chunk.");
      await press(block);
      assert.match(await status(block).innerText(), /two to 64/);
      assert.equal(await result.count(), 0);
      await boxes(block).fill(original.split("\n").filter((line) => !line.startsWith("#")).join("\n"));
      await run(block, ".atlas-result");
      assert.equal(await buttons.count(), 1);
      assert.match(await result.innerText(), /Only level zero has pairs/);
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally {
    await browser.close();
    await stack.close();
  }
});
