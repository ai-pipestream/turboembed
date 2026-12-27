import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { calls, firstScreen, lineBoxes, open, openLesson, press, run, shownCommand, typedCommand, widths } from "./lesson-page.js";
import { Stack } from "./stack.js";

const path = "/learn/models/bundles-zoo-licences";
const service = "turbo.training.v1.TurboCatalogService/";
const allow = ["/" + service + "RecordLicenceAcceptance", "/" + service + "InstallModel", "/turbo.result.v1.AnalysisService/LoadBundle"];

test("a catalog with no workbench user cannot start the installation lesson", async () => {
  const stack = await Stack.start({ models: [], zoo: true, admin: true, allow });
  const browser = await chromium.launch();
  try {
    const page = await open(browser, { width: 390, height: 844, colorScheme: "dark" }, []);
    const find = await openLesson(page, stack.url, path, 1);
    const block = find("catalog");
    assert.ok(await block.locator("button.turbo-run").isDisabled());
    assert.match(await block.innerText(), /Off: .*workbench-user/);
    assert.ok(await block.locator("img").evaluate((img) => (img as HTMLImageElement).naturalWidth > 0));
  } finally { await browser.close(); await stack.close(); }
});

test("compare licence classes before installation, then open the Models tab without making any changes", async () => {
  const stack = await Stack.start({ models: [], zoo: true, admin: true, allow, user: "lesson-reader" });
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const errors: string[] = [];
      const page = await open(browser, { width, height, touch: width === 390, colorScheme: width === 390 ? "dark" : "light" }, errors);
      const writes = allow.map((m) => calls(page, m.slice(1)));
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("catalog");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const reads = ["ListModelCatalog", "DescribeModel", "ListInstalledModels"].map((m) => calls(page, service + m));
      await run(block, ".catalog-read");
      assert.match(await block.innerText(), /absent from installed list/);
      assert.match(await block.innerText(), /MIT. Class: CLASS_PERMISSIVE/);
      const summary = block.locator(".catalog-read summary");
      if (width === 390) await summary.tap(); else await summary.press("Enter");
      const rows = block.locator(".catalog-read tbody tr");
      assert.ok(await rows.count() > 2);
      const id = "deepset-roberta-base-squad2";
      assert.deepEqual(await rows.filter({ hasText: id }).locator("td").allTextContents(), ["CC-BY-4.0", "CLASS_SHARE_ALIKE"]);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner);
      await lineBoxes(block).fill(id);
      await run(block, ".catalog-read");
      assert.match(await block.innerText(), /Class: CLASS_SHARE_ALIKE/);
      const cli = await typedCommand(await shownCommand(block), "catalog", stack.grpc, process.env.TURBO_E2E_BIN!);
      assert.ok(cli.startsWith(id));
      assert.deepEqual(reads.map((c) => c.count()), [2, 2, 2]);
      for (const version of ["1", "1-no-revision"]) {
        const ref = "minishlab-potion-base-8m@" + version;
        await lineBoxes(block).fill(ref);
        await press(block);
        assert.match(await block.innerText(), /minishlab-potion-base-8m version 1\. 4 files/);
        const output = await typedCommand(await shownCommand(block), "catalog", stack.grpc, process.env.TURBO_E2E_BIN!);
        assert.match(output, /^minishlab-potion-base-8m version 1: 4 files/);
      }
      assert.deepEqual(reads.map((c) => c.count()), [4, 4, 4]);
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
  } finally { await browser.close(); await stack.close(); }
});

test("the lesson can show the request even when the server has no catalog", async () => {
  const stack = await Stack.start({ catalog: false, admin: true, allow, user: "lesson-reader" });
  const browser = await chromium.launch();
  try {
    const page = await open(browser, { width: 390, height: 844 }, []);
    const find = await openLesson(page, stack.url, path, 1);
    const block = find("catalog");
    assert.ok(await block.locator("button.turbo-run").isDisabled());
    await shownCommand(block);
    await block.locator(".turbo-call-body").getByText(/DescribeModel/).first().waitFor({timeout: 3000});
    assert.match(await block.locator(".turbo-fields").innerText(), /minishlab-potion-base-8m/);
  } finally { await browser.close(); await stack.close(); }
});
