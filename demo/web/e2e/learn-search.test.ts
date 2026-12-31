import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, htmlTable, open, openLesson, press, run, seek, shownCommand, status, typedCommand } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, heldBack, reading, still, told, walked, WINDOWS } from "./story-page.js";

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
    await heldBack(block, "CreateIndex");
    assert.equal(create.count(), 0);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
});

test("search explains both joins and cleans up after a stopped upload", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ allow, models: [`bundle=${BUNDLES}/potion-base-8M,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const size of WINDOWS) {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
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
      await run(block);
      const text = await block.locator(".turbo-answer").innerText();
      assert.ok(text.includes("3 documents, 3 chunks. Deleted " + name), "the run used the name that the call panel showed, and deleted it");
      await panel.locator("summary").click();
      await shownCommand(block);
      assert.ok((await panel.innerText()).includes(name));
      await panel.locator("summary").click();

      const says = await told(block, 3);
      const list = block.locator(".rk-list tbody tr");
      const order = () => list.locator("b").allTextContents();
      await seek(block, 0);
      assert.equal((await order())[0], "doc-2", "doc-2 leads on words alone");
      await seek(block, 2);
      assert.deepEqual(await order(), ["doc-1", "doc-2", "doc-3"]);
      assert.ok(says[2].includes("doc-1 passes doc-2"), says[2]);
      const table = block.locator(".rk-table");
      const rows = await htmlTable(table);
      assert.deepEqual(rows.map((r) => r[4]), ["0.49125", "0.29136", "0.06446"]);
      for (const r of rows) assert.ok(Math.abs(Number(r[2]) + Number(r[3]) - Number(r[4])) < 0.00002, `${r[2]} + ${r[3]} = ${r[4]}`);
      await walked(block, block.locator(".rk-list"));
      if (size.touch) await list.nth(1).tap();
      else await list.nth(1).hover();
      assert.ok((await reading(block).innerText()).includes("doc-2"));
      await fits(page);

      // By places instead of scores: 1 / (60 + place), from each of the two searches.
      await block.locator("select").selectOption("rank");
      await run(block);
      assert.deepEqual((await htmlTable(table)).map((r) => r[4]), ["0.03252", "0.01639", "0.01587"]);
      await told(block, 3);
      await seek(block, 0);
      assert.ok((await list.first().innerText()).includes("1 / (60 + 1) = 0.01639"), await list.first().innerText());
      const cli = await typedCommand(await shownCommand(block), "search", stack.grpc, process.env.TURBO_E2E_BIN!);
      assert.match(cli, /0.01613 \+ 0.01639 = 0.03252  doc-1/);
      await boxes(block).fill("Red, kites are there.");
      await run(block);
      assert.match(await block.innerText(), /1 document, 1 chunk\. Deleted/);
      assert.equal((await htmlTable(table))[0][3], "0.01639");
      assert.deepEqual(errors, []);
      await page.route("**/upload/**/IndexDocuments", async (route) => {
        await block.locator("button.turbo-stop").click();
        await route.continue();
      });
      await press(block);
      assert.equal(await status(block).innerText(), "Stopped.");
      assert.equal(await block.locator(".turbo-answer .turbo-stage").count(), 0);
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
    await still(browser, stack.url, path, 1, { name: "search", frames: 3 });
  } finally { await browser.close(); await stack.close(); }
});
