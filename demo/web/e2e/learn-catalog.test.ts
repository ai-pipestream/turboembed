import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { calls, firstScreen, lineBoxes, open, openLesson, press, run, seek, shownCommand, typedCommand } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, heldBack, still, told, walked, WINDOWS } from "./story-page.js";

const path = "/learn/models/bundles-zoo-licences";
const service = "turbo.training.v1.TurboCatalogService/";
const allow = ["/" + service + "RecordLicenceAcceptance", "/" + service + "InstallModel", "/turbo.result.v1.AnalysisService/LoadBundle"];

test("a catalog with no workbench user cannot start the installation lesson", async () => {
  const stack = await Stack.start({ models: [], zoo: true, admin: true, allow });
  const browser = await chromium.launch();
  try {
    const page = await open(browser, { width: 390, height: 844, colorScheme: "dark" }, []);
    const find = await openLesson(page, stack.url, path, 2);
    const block = find("catalog");
    await heldBack(block, "workbench-user");
  } finally { await browser.close(); await stack.close(); }
});

test("compare licence classes before installation, then open the Models tab without making any changes", async () => {
  const stack = await Stack.start({ models: [], zoo: true, admin: true, allow, user: "lesson-reader" });
  const browser = await chromium.launch();
  try {
    for (const size of WINDOWS) {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const writes = allow.map((m) => calls(page, m.slice(1)));
      const find = await openLesson(page, stack.url, path, 2);
      const block = find("catalog");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const reads = ["ListModelCatalog", "DescribeModel", "ListInstalledModels"].map((m) => calls(page, service + m));
      await run(block);
      const says = await told(block, 4);
      assert.ok(says[1].includes("“minishlab-potion-base-8m”") && says[1].includes("4 files"), says[1]);
      assert.ok(says[2].includes("Its own licence is MIT") && says[2].includes("picks the shelf: permissive"), says[2]);
      assert.ok(says[3].includes("no terms to accept"), says[3]);
      await seek(block, 3);
      assert.deepEqual(await block.locator(".ct-states b").allTextContents(), ["Listed: yes", "Installed: no", "Loaded: no"]);
      await walked(block, block.locator(".ct-shelves"));
      const summary = block.locator(".catalog-read summary");
      if (size.touch) await summary.tap(); else await summary.press("Enter");
      const rows = block.locator(".catalog-read tbody tr");
      assert.ok(await rows.count() > 2);
      const id = "deepset-roberta-base-squad2";
      assert.deepEqual(await rows.filter({ hasText: id }).locator("td").allTextContents(), ["CC-BY-4.0", "CLASS_SHARE_ALIKE"]);
      await fits(page);
      assert.ok(says[0].includes(`${await rows.count()} things`), says[0]);
      await lineBoxes(block).fill(id);
      await run(block);
      assert.ok((await told(block, 4))[2].includes("picks the shelf: share-alike"));
      const cli = await typedCommand(await shownCommand(block), "catalog", stack.grpc, process.env.TURBO_E2E_BIN!);
      assert.ok(cli.startsWith(id));
      assert.deepEqual(reads.map((c) => c.count()), [2, 2, 2]);
      for (const version of ["1", "1-no-revision"]) {
        const ref = "minishlab-potion-base-8m@" + version;
        await lineBoxes(block).fill(ref);
        await press(block);
        assert.ok((await told(block, 4))[1].includes("“minishlab-potion-base-8m”, version 1: 4 files"));
        const output = await typedCommand(await shownCommand(block), "catalog", stack.grpc, process.env.TURBO_E2E_BIN!);
        assert.match(output, /^minishlab-potion-base-8m version 1: 4 files/);
      }
      assert.deepEqual(reads.map((c) => c.count()), [4, 4, 4]);
      // The second block: a friendly licence of its own, and a training source that puts it on the strictest shelf.
      const strict = find("catalog", 1);
      await run(strict);
      const why = (await told(strict, 4)).slice(2);
      assert.ok(why[0].includes("Its own licence is Apache-2.0") && why[0].includes("The Pile") && why[0].includes("local only"), why[0]);
      assert.ok(why[1].includes("you'd first accept") && why[1].includes("You haven't done that by reading this"), why[1]);
      const link = block.getByRole("link", { name: "Open in the Models tab" });
      assert.equal(await link.getAttribute("title"), "Opens the workbench's Models tab.");
      await link.click();
      await page.locator("#models-catalog-load").click();
      await page.locator("#models-filter").fill("minishlab-potion-base-8m");
      const entry = page.locator("#models-catalog .entry:visible").filter({ hasText: "minishlab-potion-base-8m" });
      await entry.waitFor();
      assert.ok(await entry.getByRole("button", { name: "Install", exact: true }).isEnabled());
      assert.deepEqual(writes.map((c) => c.count()), [0, 0, 0]);
      assert.deepEqual(errors, []);
      await page.close();
    }
    await still(browser, stack.url, path, 2, { name: "catalog", frames: 4 });
  } finally { await browser.close(); await stack.close(); }
});

test("the lesson can show the request even when the server has no catalog", async () => {
  const stack = await Stack.start({ catalog: false, admin: true, allow, user: "lesson-reader" });
  const browser = await chromium.launch();
  try {
    const page = await open(browser, { width: 390, height: 844 }, []);
    const find = await openLesson(page, stack.url, path, 2);
    const block = find("catalog");
    assert.ok(await block.locator("button.turbo-run").isDisabled());
    await shownCommand(block);
    await block.locator(".turbo-call-body").getByText(/DescribeModel/).first().waitFor({timeout: 3000});
    assert.match(await block.locator(".turbo-fields").innerText(), /minishlab-potion-base-8m/);
  } finally { await browser.close(); await stack.close(); }
});
