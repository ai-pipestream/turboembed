// Two local packages under their own terms. Never fetch either from a test.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, lineBoxes, open, openLesson, press, run, shownCommand, status, typedCommand, widths } from "./lesson-page.js";

const path = "/learn/entities/relations";
const local = process.env.TURBO_E2E_RELATIONS_URL;

test("without the two packages the lesson shows the graph and sends no document", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const sent = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("relations");
    assert.equal(await block.getAttribute("data-turbo-live"), "off");
    assert.ok(await block.locator("img").evaluate((e) => (e as HTMLImageElement).naturalWidth > 0));
    assert.match(await block.innerText(), /No loaded model supports the open-span task/);
    assert.match(await page.locator(".lesson-server").innerText(), /No loaded model supports the relation task/);
    assert.equal(sent.count(), 0);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("GLiNER and GLiNER2 on the same graph, two arrows, one arrow and a missed negation", { skip: !local }, async () => {
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const errors: string[] = [];
      const touch = width === 390;
      const page = await open(browser, { width, height, touch, colorScheme: touch ? "dark" : "light" }, errors);
      const find = await openLesson(page, local!, path, 1);
      const block = find("relations");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const analyze = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      const inspect = calls(page, "turbo.result.v1.AnalysisService/InspectDocumentGraph");
      const draw = ".relations-result";
      await run(block, draw);
      assert.deepEqual([analyze.count(), inspect.count()], [1, 1]);
      assert.equal(await block.locator(".node").count(), 4);
      assert.equal(await block.locator(".edge path").count(), 2);
      const list = block.locator(".relation-list li");
      assert.deepEqual(await list.allInnerTexts(), [
        "[0] Maya Chen → founded → [1] Birch Labs (score 1.000)",
        "[3] Birch Labs → based in → [4] Paris (score 1.000)",
      ]);
      const birch = block.locator(".node").filter({ hasText: "Birch Labs" });
      if (touch) await birch.tap();
      else await birch.focus();
      assert.match(await block.locator(".info").innerText(), /2 mentions.*founded.*based in/);
      const command = await shownCommand(block);
      assert.match(command, /--model 'gliner-small'/);
      assert.match(command, /--relation-model 'relations'/);
      const grpc = process.env.TURBO_MANUAL_RELATIONS_SERVER;
      if (grpc) {
        const out = await typedCommand(command, "relations", grpc, process.env.TURBO_E2E_BIN!);
        assert.match(out, /\[3\] Birch Labs -> based in -> \[4\] Paris/);
      }
      await block.locator("details.turbo-call summary").click();
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `${wide} > ${inner}`);
      await lineBoxes(block).fill("founded");
      await run(block, draw);
      assert.equal(await list.count(), 1);
      assert.match(await list.first().innerText(), /founded/);
      await lineBoxes(block).fill("founded, based in");
      await boxes(block).fill("Maya Chen founded Birch Labs in London.");
      await run(block, draw);
      assert.match(await list.nth(1).innerText(), /based in → \[2\] London \(score 1.000\)/);
      await boxes(block).fill("Maya Chen did not found Birch Labs in London.");
      await run(block, draw);
      assert.match(await list.first().innerText(), /founded.*score 0.935/);
      await boxes(block).fill("It was sunny.");
      await run(block, draw);
      assert.match(await block.innerText(), /No mentions found/);
      assert.equal(await list.count(), 0);
      await boxes(block).fill("Maya Chen married John Brown. John Brown married Maya Chen.");
      await lineBoxes(block).fill("married, spouse, husband, wife");
      await run(block, draw);
      assert.match(await block.innerText(), /Several arrows/);
      assert.equal(await list.count(), 7);
      assert.equal(await block.locator(".edge path").count(), 4);
      assert.equal(await block.locator(".edge-name").count(), 0);
      await lineBoxes(block).fill("empty,");
      await press(block);
      assert.match(await status(block).innerText(), /one to four/);
      assert.deepEqual([analyze.count(), inspect.count()], [6, 6]);
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally {
    await browser.close();
  }
});
