import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, htmlTable, open, openLesson, seek, shownCommand, status } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, heldBack, refused, told, walked } from "./story-page.js";

const path = "/learn/models/train-static";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const service = "turbo.training.v1.TurboTrainingService/";
const allow = ["TrainStaticModel", "DeleteStaticModel"].map((m) => "/" + service + m);

test("no training through a read-only workbench", async () => {
  const browser = await chromium.launch();
  try {
    const page = await open(browser, { width: 390, height: 844, colorScheme: "dark" }, []);
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("distill");
    await heldBack(block, "TrainStaticModel");
  } finally { await browser.close(); }
});

test("distill MiniLM once, inspect the stages and cosines at two widths, then confirm cleanup", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ allow, admin: true, models: [`name=minilm,bundle=${BUNDLES}/all-minilm-l6-v2,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844, touch: true, colorScheme: "dark" }, errors);
    const find = await openLesson(page, stack.url, path, 1);
    const block = find("distill");
    const at = await firstScreen(page, block);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
    const train = calls(page, service + "TrainStaticModel");
    const remove = calls(page, service + "DeleteStaticModel");
    const infer = calls(page, "inference.GRPCInferenceService/ModelInfer");
    await block.locator("button.turbo-run").tap();
    const region = block.getByRole("region", { name: "Training stages" });
    const rows = region.locator("tbody tr");
    await rows.first().waitFor();
    // Walk to Kept as soon as it arrives. The first Embedding report can
    // take a full batch on the CPU. It must leave Kept selected.
    await rows.nth(1).waitFor();
    await region.press("Home");
    await region.press("ArrowDown");
    assert.equal(await rows.locator("th").nth(1).innerText(), "Kept");
    const stageLine = block.locator(".training-lesson > .turbo-pointed");
    assert.match(await stageLine.innerText(), /Kept/);
    await block.locator(".rk-list").waitFor({ timeout: 600000 });
    await block.locator("button.turbo-stop").waitFor({ state: "hidden" });
    assert.match(await status(block).innerText(), /Verified, used and removed table-/);
    assert.deepEqual(await rows.locator("th").allTextContents(), ["Admitted", "Kept", "Embedding", "Reduced", "Measured", "Sealed", "Loaded"]);
    assert.equal(await rows.nth(2).locator("td").innerText(), "29525 of 29525 rows");
    assert.equal(await region.locator("tbody tr.lit th").innerText(), "Kept");
    assert.match(await stageLine.innerText(), /Kept/);
    await region.press("ArrowDown");
    assert.match(await stageLine.innerText(), /Embedding/);
    await region.press("Escape");
    await rows.nth(3).tap();
    assert.match(await stageLine.innerText(), /Reduced. 16 dimensions/);
    // The dogs that chase cats and the cats that chase dogs: the table gives them one average.
    await told(block, 2);
    const table = block.locator(".rk-table");
    const scores = await htmlTable(table);
    assert.equal(scores.length, 3);
    for (const [r, want] of [0.987, 0.664, 0.074].entries()) assert.ok(Math.abs(Number(scores[r][1]) - want) < 0.001, `${scores[r].join(", ")}: the teacher gives ${want}`);
    assert.equal(scores[0][2], "1.000");
    await seek(block, 1);
    assert.equal(await block.locator(".bg-view.bg-bags").count(), 1, "the words lie in a bag for the table");
    await walked(block.locator(".rc-figure"), block.locator(".rk-list"));
    for (const width of [390, 1280]) {
      await page.setViewportSize({ width, height: 844 });
      await fits(page);
      assert.ok(await region.evaluate((e) => e.scrollWidth <= e.clientWidth));
    }
    await region.focus();
    await region.press("End");
    assert.match(await stageLine.innerText(), /Loaded/);
    assert.match(await shownCommand(block), /--teacher 'minilm'/);
    await boxes(block).fill("one line");
    assert.match(await refused(block), /two to five lines/);
    assert.deepEqual([train.count(), infer.count(), remove.count()], [1, 2, 1]);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); await stack.close(); }
});
