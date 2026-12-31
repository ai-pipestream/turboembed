import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, htmlTable, open, openLesson, press, run, seek, shownCommand, status, typedCommand } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, heldBack, still, told, walked, WINDOWS } from "./story-page.js";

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
    await heldBack(block, "LearnVocabulary");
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
    for (const size of WINDOWS) {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("drift");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const deletions = [search + "DeleteIndex", search + "DeleteCollection", vocab + "DeleteVocabularyArtifact"].map((m) => calls(page, m));
      const watch = calls(page, search + "WatchCollection");
      const rows = block.locator(".drift-lesson .rk-list tbody tr");
      // While the documents go in, the list has a row for every report that came back, and no more.
      const uploads: number[] = [];
      await page.route("**/upload/**/IndexDocuments", async (route) => {
        uploads.push(await rows.count());
        if (uploads.length === 11) await block.locator("button.turbo-stop").click();
        await route.continue();
      });
      await run(block);
      assert.deepEqual(uploads, [0, 1, 2, 3, 4]);
      assert.match(await status(block).innerText(), /Removed index and collection drift-.* and vocabulary vocab-/);
      const says = await told(block, 6);
      assert.ok(says[0].includes("11 words, learned from 2 lines"), says[0]);
      const read: number[] = [];
      for (let n = 0; n < 6; n++) {
        await seek(block, n);
        read.push((await rows.locator(".rk-place").allTextContents()).filter((place) => place !== "").length);
      }
      assert.deepEqual(read, [0, 1, 2, 3, 4, 5], "a document a frame");
      const reports = await htmlTable(block.locator(".rk-table"));
      const outside = new Set(reports.flatMap((r) => (r[2] === "(none)" ? [] : r[2].split(", "))));
      assert.deepEqual(new Set(await block.locator(".dr-out:not(.dr-later)").allTextContents()), outside);
      assert.equal(await block.locator(".dr-out").count(), outside.size, "each word outside the list is on the pile once");
      assert.deepEqual(reports.map((r) => r[3]), ["0.0%", "50.0%", "71.4%", "60.0%", "14.3%"]);
      assert.equal(reports[2][2], "at, left, noon, station, train");
      assert.ok((await walked(block, block.locator(".rk-list"))).length > 0);
      await fits(page);
      const cli = await typedCommand(await shownCommand(block), "drift", stack.grpc, process.env.TURBO_E2E_BIN!);
      assert.match(cli, /3  71.4%  at, left, noon, station, train  the train left the station at noon/);

      // Learn from the documents themselves and nothing is left outside.
      const texts = await boxes(block).nth(1).inputValue();
      const original = await boxes(block).first().inputValue();
      await boxes(block).first().fill(texts);
      await run(block);
      assert.deepEqual((await htmlTable(block.locator(".rk-table"))).map((r) => r[3]), ["0.0%", "0.0%", "0.0%", "0.0%", "0.0%"]);
      await boxes(block).first().fill(original);
      await press(block);
      assert.equal(await status(block).innerText(), "Stopped.");
      assert.equal(await rows.count(), 0);
      assert.equal(watch.count(), 3);
      assert.deepEqual(deletions.map((c) => c.count()), [3, 3, 3]);
      assert.deepEqual(errors, []);
      await page.close();
    }
    await still(browser, stack.url, path, 1, { name: "drift", frames: 6 });
  } finally { await browser.close(); await stack.close(); }
});
