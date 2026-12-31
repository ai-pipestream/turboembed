// Two models in turn: one puts the passages in order, the other looks for the answer in each.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, htmlTable, lineBoxes, open, openLesson, run, seek, shownCommand, typedCommand } from "./lesson-page.js";
import { fits, heldBack, reading, refused, still, told, walked, WINDOWS } from "./story-page.js";

const path = "/learn/retrieval/rerank-and-answers";
const local = process.env.TURBO_E2E_ANSWERS_URL;

for (const size of WINDOWS) {
  test(`without the models both pictures remain readable at ${size.width}`, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 2);
      for (const nth of [0, 1]) await heldBack(find("answers", nth), "rerank");
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });

  test(`a highly ranked passage can leave the reader without an answer at ${size.width}`, { skip: !local }, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, local!, path, 2);
      const block = find("answers");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const rank = calls(page, "turbo.result.v1.AnalysisService/RerankAndHighlight");
      await run(block);
      const says = await told(block, 3);
      const list = block.locator(".rk-list tbody tr");
      const order = () => list.locator("b").allTextContents();
      await seek(block, 0);
      assert.deepEqual(await order(), ["p1", "p2", "p3"], "the order the passages were sent in");
      await seek(block, 1);
      assert.deepEqual(await order(), ["p2", "p1", "p3"]);
      assert.ok(says[1].includes("p2 goes from place 2 to first"), says[1]);
      await seek(block, 2);
      assert.equal(await list.first().locator("mark").innerText(), "under the footbridge");
      assert.ok(says[2].includes("“under the footbridge”") && says[2].includes("abstains"), says[2]);
      const table = block.locator(".rk-table");
      const rows = await htmlTable(table);
      assert.deepEqual(rows.map((r) => [r[0], r[2], r[3]]), [["p2", "under the footbridge", "24..44"], ["p1", "abstained", ""], ["p3", "abstained", ""]]);
      assert.ok(Math.abs(Number(rows[1][4]) - 0.84891) < 0.001, rows[1][4]);
      assert.ok((await walked(block, block.locator(".rk-list"))).includes("p2"));
      if (size.touch) {
        await list.nth(1).tap();
        assert.ok((await reading(block).innerText()).includes("p1"));
      }
      await fits(page);
      const cli = await typedCommand(await shownCommand(block), "answers", process.env.TURBO_MANUAL_ANSWERS_SERVER!, process.env.TURBO_E2E_BIN!);
      assert.match(cli, /p2 +0\.999\d+ +24\.\.44 +under the footbridge/);
      // A bicycle is one character, and two UTF-16 units: the places count characters.
      await boxes(block).fill((await boxes(block).inputValue()).replace("Mina", "🚲 Mina"));
      await run(block);
      assert.equal((await htmlTable(table))[0][3], "26..46");
      await lineBoxes(block).fill("When was the red kite lost?");
      await run(block);
      await seek(block, 2);
      assert.equal(await list.first().locator("mark").innerText(), "Tuesday");
      await lineBoxes(block).fill("x".repeat(49));
      assert.ok((await refused(block)).includes("up to 48"));
      assert.equal(rank.count(), 3);

      // The second block: the best passage scores above 0.99 and nobody answers.
      const none = find("answers", 1);
      await run(none);
      const last = (await told(none, 3))[2];
      assert.ok(last.includes("no answer in any of them"), last);
      const scored = await htmlTable(none.locator(".rk-table"));
      assert.deepEqual(scored.map((r) => r[2]), ["abstained", "abstained", "abstained"]);
      assert.ok(Number(scored[1][4]) > 0.99, scored[1][4]);
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });
}

test("a reader who wants no motion gets the answer at once", { skip: !local }, async () => {
  const browser = await chromium.launch();
  try { await still(browser, local!, path, 2, { name: "answers", frames: 3 }); } finally { await browser.close(); }
});
