import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, open, openLesson, press, run, shownCommand, status, typedCommand, widths } from "./lesson-page.js";
import { Stack } from "./stack.js";

const path = "/learn/retrieval/vocabulary-and-drift";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const search = "turbo.search.v1.TurboSearchService/";
const vocab = "turbo.vocabulary.v1.TurboVocabularyService/";
const allow = [
  ...["CreateIndex", "SetCollection", "IndexDocuments", "DeleteIndex", "DeleteCollection"].map((m) => "/" + search + m),
  "/" + vocab + "LearnVocabulary", "/" + vocab + "DeleteVocabularyArtifact",
];

test("a read-only server explains the missing permission and keeps the picture", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844, colorScheme: "dark" }, errors);
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("drift");
    assert.ok(await block.locator("button.turbo-run").isDisabled());
    assert.match(await block.innerText(), /LearnVocabulary/);
    assert.ok(await block.locator("img").evaluate((img) => (img as HTMLImageElement).naturalWidth > 0));
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
});

test("a listener forwarding writes still needs an admin server", async () => {
  const stack = await Stack.start({ allow });
  const browser = await chromium.launch();
  try {
    const page = await open(browser, { width: 1280, height: 800, colorScheme: "light" }, []);
    const find = await openLesson(page, stack.url, path, 1);
    const block = find("drift");
    assert.match(await block.innerText(), /Off: .*--admin/);
    assert.ok(await block.locator("button.turbo-run").isDisabled());
  } finally { await browser.close(); await stack.close(); }
});

test("the watch reports each committed document before the next upload, and Stop cleans up", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ allow, admin: true, models: [`bundle=${BUNDLES}/potion-base-8M,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const errors: string[] = [];
      const touch = width === 390;
      const page = await open(browser, { width, height, touch, colorScheme: touch ? "dark" : "light" }, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("drift");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const deletions = [search + "DeleteIndex", search + "DeleteCollection", vocab + "DeleteVocabularyArtifact"].map((m) => calls(page, m));
      const watch = calls(page, search + "WatchCollection");
      const rows = block.locator(".drift-lesson tbody tr");
      const region = block.getByRole("region", { name: "Drift reports in arrival order" });
      const uploads: number[] = [];
      await page.route("**/upload/**/IndexDocuments", async (route) => {
        uploads.push(await rows.count());
        if (!touch && uploads.length === 3) {
          await region.focus();
          await region.press("End");
          assert.match(await block.locator(".turbo-pointed").innerText(), /Report 2\./);
        }
        if (uploads.length === 7) await block.locator("button.turbo-stop").click();
        await route.continue();
      });
      await run(block, ".drift-lesson tbody tr");
      assert.deepEqual(uploads, [0, 1, 2]);
      assert.match(await status(block).innerText(), /Removed index and collection drift-.* and vocabulary vocab-/);
      assert.match(await block.innerText(), /Baseline: kite, blue, red/);
      assert.deepEqual(await rows.locator("td:last-child").allTextContents(), ["0.0%", "50.0%", "66.7%"]);
      if (touch) await rows.last().tap();
      else await region.press("ArrowDown");
      assert.match(await block.locator(".turbo-pointed").innerText(), /Report 3. 66.7% outside. Terms: train/);
      assert.ok(await region.evaluate((e) => e.scrollWidth <= e.clientWidth));
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner);
      const cli = await typedCommand(await shownCommand(block), "drift", stack.grpc, process.env.TURBO_E2E_BIN!);
      assert.match(cli, /3  66.7%  train  train train kite/);
      await boxes(block).first().fill("red kite\nblue kite\nblue train");
      await run(block, ".drift-lesson tbody tr");
      assert.deepEqual(await rows.locator("td:last-child").allTextContents(), ["0.0%", "0.0%", "0.0%"]);
      await press(block);
      assert.equal(await status(block).innerText(), "Stopped.");
      assert.equal(await rows.count(), 0);
      assert.equal(watch.count(), 3);
      assert.deepEqual(deletions.map((c) => c.count()), [3, 3, 3]);
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally { await browser.close(); await stack.close(); }
});
