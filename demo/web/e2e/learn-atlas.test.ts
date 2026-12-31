// Both levels come from the same graph. Zooming out is local.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, htmlTable, open, openLesson, run, seek, status } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, heldBack, reading, refused, still, told, walked, WINDOWS } from "./story-page.js";

const path = "/learn/chunking/levels-and-map";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";

test("a reader without Potion sees the picture of the map", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("atlas");
    await heldBack(block, "potion-base-8M");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("twelve chunks and four sections, term occurrences and the original cosines", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/potion-base-8M,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const size of WINDOWS) {
      const { touch } = size;
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("atlas");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const analyze = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      const project = calls(page, "turbo.result.v1.AnalysisService/ProjectChunks");
      await run(block);
      const result = block.locator(".atlas-result");
      assert.match(await status(block).innerText(), /3 calls/);

      // The walk: a section a frame, each with its closest match before it, then four dots for twelve.
      const says = await told(block, 6);
      for (const [n, want] of ["12 chunks", "“The railway”", "4 with 1, at 0.340", "8 with 1, at 0.282", "10 with 1, at 0.779", "“The railway” and “The return”, at 0.876"].entries()) assert.ok(says[n].includes(want), says[n]);
      const dots = block.locator(".aw-dot");
      assert.equal(await dots.count(), 12);
      const here = (): Promise<number> => block.locator(".aw-dot:not(.aw-later):not(.aw-gone)").count();
      const seen: number[] = [];
      for (let n = 0; n < 6; n++) {
        await seek(block, n);
        seen.push(await here());
      }
      assert.deepEqual(seen, [12, 3, 6, 9, 12, 0], "the dots that have been read");
      assert.equal(await block.locator(".aw-section.on").count(), 4);
      const rows = await htmlTable(block.getByRole("group", { name: "Each chunk with the one closest to it" }).locator("table"));
      assert.equal(rows.length, 12);
      assert.deepEqual([rows[0].slice(2), rows[9].slice(2)], [["10", "0.779"], ["1", "0.779"]]);
      // The highest cosine of the table is the one that the last section's frame names.
      assert.equal(Math.max(...rows.map((r) => Number(r[3]))), 0.779);
      await seek(block, 0);
      const map = block.locator(".aw-frame");
      assert.ok((await walked(block, map, "ArrowRight")).includes("The morning train"));
      // The dots were gathered at their sections, and travel back to their places first.
      await dots.evaluateAll((all) => Promise.all(all.flatMap((dot) => dot.getAnimations().map((a) => a.finished))));
      // Chunks 2 and 11 are nearly on top of each other, and 10 is close to them. Each can be read.
      for (const i of [1, 10, 9]) {
        const box = await dots.nth(i).locator(".aw-mark").boundingBox();
        if (!box) throw new Error(`Dot ${i + 1} is missing.`);
        const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
        if (touch) await page.touchscreen.tap(x, y);
        else await page.mouse.move(x, y);
        assert.ok((await reading(block).innerText()).startsWith(`Chunk ${i + 1},`), `dot ${i + 1}: ${await reading(block).innerText()}`);
      }
      assert.ok((await reading(block).innerText()).includes("Our train was waiting"));
      await fits(page);

      // Under the walk, the words and the pairs of either level.
      const buttons = result.locator(".atlas-choose button");
      assert.deepEqual(await buttons.allTextContents(), ["Level 0 (12 chunks)", "Level 1 (4 chunks)"]);
      const more = result.locator("details.atlas-more");
      const unfold = async (): Promise<void> => {
        for (let i = 0; i < 2; i++) if (!(await more.nth(i).evaluate((d) => (d as HTMLDetailsElement).open))) await more.nth(i).locator("summary").click();
        // Each part is drawn when it opens, a moment after the click.
        await result.locator(".matrix canvas").waitFor();
        await result.locator(".legend button").first().waitFor();
      };
      await unfold();
      assert.equal(await result.locator(".matrix rect.block").count(), 4);
      assert.ok(await result.locator("canvas").evaluate((e) => {
        const c = e as HTMLCanvasElement;
        const rgba = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
        const colours = new Set<number>();
        for (let i = 0; i < rgba.length; i += 4) colours.add(rgba[i]);
        return colours.size > 8;
      }), "the matrix is drawn");
      await fits(page);
      if (touch) await buttons.nth(1).tap();
      else await buttons.nth(1).press("Enter");
      await unfold();
      const train = result.locator(".legend button", { hasText: "train" });
      if (touch) await train.tap();
      else await train.press("Enter");
      assert.equal(await result.locator("mark.occ").count(), 8);
      assert.match(await result.locator(".atlas-level .info").first().innerText(), /chunks 1, 4/);
      const plot = result.locator(".plot");
      if (touch) {
        const rect = await plot.boundingBox();
        if (!rect) throw new Error("The matrix is missing.");
        await plot.tap({ position: { x: rect.width * 7 / 8, y: rect.height / 8 } });
      } else {
        for (let i = 0; i < 3; i++) await plot.press("ArrowRight");
      }
      assert.match(await result.locator(".matrix .info").innerText(), /chunk 1 and chunk 4: cosine 0.876/);
      assert.deepEqual([analyze.count(), project.count()], [1, 2], "changing the level asks the server nothing");

      const original = await boxes(block).inputValue();
      await boxes(block).fill("One chunk.");
      assert.match(await refused(block), /two to 64/);
      await boxes(block).fill(original.split("\n").filter((line) => !line.startsWith("#")).join("\n"));
      await run(block);
      assert.equal(await buttons.count(), 1, "without headings there is one level");
      assert.deepEqual(errors, []);
      await page.close();
    }
    await still(browser, stack.url, path, 1, { name: "atlas", frames: 6 });
  } finally {
    await browser.close();
    await stack.close();
  }
});
