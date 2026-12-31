// Two local packages under their own terms. Never fetch either from a test.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, htmlTable, lineBoxes, open, openLesson, press, run, seek, shownCommand, status, typedCommand } from "./lesson-page.js";
import { fits, heldBack, still, told, walked, WINDOWS } from "./story-page.js";

const path = "/learn/entities/relations";
const local = process.env.TURBO_E2E_RELATIONS_URL;

test("without the two packages the lesson shows its picture and sends no document", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const sent = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("relations");
    await heldBack(block, "No loaded model supports the open-span task");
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
    for (const size of WINDOWS) {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, local!, path, 1);
      const block = find("relations");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const analyze = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      const inspect = calls(page, "turbo.result.v1.AnalysisService/InspectDocumentGraph");
      await run(block);
      assert.deepEqual([analyze.count(), inspect.count()], [1, 1]);
      const says = await told(block, 5);
      const heads = block.locator("path.al-head");
      const drawn: number[] = [];
      for (let n = 0; n < 5; n++) {
        await seek(block, n);
        drawn.push(await heads.count());
      }
      assert.deepEqual(drawn, [0, 1, 2, 2, 2], "one arrow at a time");
      assert.ok(says[3].includes("Nobody checked"), says[3]);
      assert.ok(says[4].includes("Maya Chen, founded, Birch Labs, based in, Paris") && says[4].includes("“London” has no arrow"), says[4]);
      const table = block.locator(".rk-table");
      assert.deepEqual(await htmlTable(table), [
        ["[0] Maya Chen", "founded", "[1] Birch Labs", "1.000"],
        ["[3] Birch Labs", "based in", "[4] Paris", "1.000"],
      ]);
      const read = await walked(block, block.getByRole("group", { name: "Every arrow with its score" }));
      assert.ok(read.includes("Maya Chen") && read.includes("founded"), read);
      const command = await shownCommand(block);
      assert.match(command, /--model 'gliner-small'/);
      assert.match(command, /--relation-model 'relations'/);
      const grpc = process.env.TURBO_MANUAL_RELATIONS_SERVER;
      if (grpc) {
        const out = await typedCommand(command, "relations", grpc, process.env.TURBO_E2E_BIN!);
        assert.match(out, /\[3\] Birch Labs -> based in -> \[4\] Paris/);
      }
      await block.locator("details.turbo-call summary").click();
      await fits(page);

      const original = await boxes(block).inputValue();
      const rows = (): Promise<string[][]> => htmlTable(table);
      await lineBoxes(block).fill("founded");
      await run(block);
      assert.deepEqual((await rows()).map((r) => r[1]), ["founded"]);
      await lineBoxes(block).fill("founded, based in");
      // The lesson's exercise: the opposite, with the number that the lesson quotes.
      await boxes(block).fill(original.replace("founded", "did not found"));
      await run(block);
      assert.deepEqual((await rows())[0].slice(1), ["founded", "[1] Birch Labs", "0.968"]);
      await boxes(block).fill("Maya Chen founded Birch Labs in London.");
      await run(block);
      assert.deepEqual((await rows())[1].slice(1), ["based in", "[2] London", "1.000"]);
      await boxes(block).fill("It was sunny.");
      await press(block);
      assert.match(await block.innerText(), /finds no names here/);
      assert.equal(await heads.count(), 0);
      await boxes(block).fill("Maya Chen married John Brown. John Brown married Maya Chen.");
      await lineBoxes(block).fill("married, spouse, husband, wife");
      await run(block);
      assert.equal((await rows()).length, 7);
      assert.equal(await heads.count(), 0, "a new answer starts with the names alone");
      await fits(page);
      await lineBoxes(block).fill("empty,");
      await press(block);
      assert.match(await status(block).innerText(), /one to four/);
      assert.deepEqual([analyze.count(), inspect.count()], [6, 6]);
      assert.deepEqual(errors, []);
      await page.close();
    }
    await still(browser, local!, path, 1, { name: "relations", frames: 5 });
  } finally {
    await browser.close();
  }
});
