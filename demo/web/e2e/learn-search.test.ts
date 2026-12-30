import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, open, openLesson, press, run, shownCommand, status, typedCommand, widths } from "./lesson-page.js";
import { Stack } from "./stack.js";

const path = "/learn/retrieval/index-and-search";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const service = "turbo.search.v1.TurboSearchService/";
const allow = ["CreateIndex", "IndexDocuments", "DeleteIndex", "DeleteCollection"].map((m) => "/" + service + m);

test("a default workbench keeps the illustration and never creates an index", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844, colorScheme: "dark" }, errors);
    const create = calls(page, service + "CreateIndex");
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("search");
    assert.ok(await block.locator("button.turbo-run").isDisabled());
    assert.match(await block.innerText(), /CreateIndex/);
    assert.ok(await block.locator("img").evaluate((img) => (img as HTMLImageElement).naturalWidth > 0));
    assert.equal(create.count(), 0);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
});

test("search explains both joins and cleans up after a stopped upload", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ allow, models: [`bundle=${BUNDLES}/potion-base-8M,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const errors: string[] = [];
      const touch = width === 390;
      const page = await open(browser, { width, height, touch, colorScheme: touch ? "dark" : "light" }, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("search");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const create = calls(page, service + "CreateIndex");
      const collections = calls(page, service + "DeleteCollection");
      const drop = calls(page, service + "DeleteIndex");
      await shownCommand(block);
      const panel = block.locator("details.turbo-call");
      await panel.locator(".turbo-fields").waitFor();
      const name = (await panel.innerText()).match(/lesson-[a-f0-9]{32}/)![0];
      await run(block, ".search-lesson");
      assert.ok((await block.locator(".search-lesson").innerText()).includes(name));
      await panel.locator("summary").click();
      await shownCommand(block);
      assert.ok((await panel.innerText()).includes(name));
      await panel.locator("summary").click();
      assert.match(await block.innerText(), /3 documents, 3 chunks. Deleted lesson-[a-f0-9]{32}/);
      const rows = block.locator(".search-lesson tbody tr");
      const totals = rows.locator("td:last-child");
      assert.deepEqual(await totals.allTextContents(), ["0.49125", "0.29136", "0.06446"]);
      const region = block.getByRole("region", { name: "Score contributions" });
      if (touch) await rows.nth(1).tap();
      else { await region.focus(); await region.press("ArrowDown"); await region.press("ArrowDown"); }
      assert.match(await block.locator(".turbo-pointed").innerText(), /doc-2. Words 0.29136, Phrase 0.00000/);
      assert.ok(await region.evaluate((e) => e.scrollWidth <= e.clientWidth));
      assert.ok(await totals.first().evaluate((e) => e.getBoundingClientRect().width >= 45));
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner);
      await block.locator("select").selectOption("rank");
      await run(block, ".search-lesson");
      assert.deepEqual(await totals.allTextContents(), ["0.03252", "0.01639", "0.01587"]);
      const cli = await typedCommand(await shownCommand(block), "search", stack.grpc, process.env.TURBO_E2E_BIN!);
      assert.match(cli, /0.01613 \+ 0.01639 = 0.03252  doc-1/);
      await boxes(block).fill("Red, kites are there.");
      await run(block, ".search-lesson");
      assert.match(await block.innerText(), /1 document, 1 chunk\. Deleted/);
      assert.match(await rows.first().innerText(), /Phrase 0.01639/);
      assert.deepEqual(errors, []);
      await page.route("**/upload/**/IndexDocuments", async (route) => {
        await block.locator("button.turbo-stop").click();
        await route.continue();
      });
      await press(block);
      assert.equal(await status(block).innerText(), "Stopped.");
      assert.equal(await block.locator(".search-lesson").count(), 0);
      assert.equal(collections.count(), 4);
      assert.deepEqual([create.count(), drop.count()], [4, 4]);
      await page.route("**/DeleteIndex", (route) => route.abort());
      await press(block);
      assert.match(await block.getByRole("alert").innerText(), /Could not confirm deletion of lesson-/);
      await page.unroute("**/DeleteIndex");
      await page.route("**/upload/**/IndexDocuments", async (route) => {
        await route.fetch();
        await route.abort();
      });
      await press(block);
      assert.match(await block.getByRole("alert").last().innerText(), /Upload unconfirmed/);
      assert.equal(collections.count(), 6);
      await page.close();
    }
  } finally { await browser.close(); await stack.close(); }
});
