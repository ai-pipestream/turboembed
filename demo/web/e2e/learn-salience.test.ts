// YAKE needs no weights. Use a separately supplied model for the comparison.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, htmlTable, lineBoxes, open, openLesson, run, seek, shownCommand, typedCommand } from "./lesson-page.js";
import { fits, heldBack, reading, refused, still, told, walked, wantsWords, WINDOWS } from "./story-page.js";

const path = "/learn/retrieval/keywords-and-sparse";
const local = process.env.TURBO_E2E_SPARSE_URL;

for (const size of WINDOWS) {
  test(`the keywords run without a sparse model at ${size.width}`, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 2);
      const block = find("salience");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      await heldBack(find("salience", 1), "local OpenSearch sparse model");
      await run(block);
      const says = await told(block, 2);
      assert.ok(says[1].includes("“express train left” comes first with 1.0000") && says[1].includes("“river” last with 0.0000"), says[1]);
      const list = block.locator(".rk-list tbody tr");
      await seek(block, 1);
      assert.deepEqual(await list.locator(".rk-place").allTextContents(), ["1", "2", "3", "3", "5", "6", "7"], "equal scores share a place");
      assert.equal((await htmlTable(block.locator(".rk-table"))).length, 7);
      await walked(block, block.locator(".rk-list"));
      // A phrase pointed at is marked in the passage, also after a character that takes four bytes.
      await boxes(block).fill("🚆 " + (await boxes(block).inputValue()));
      await run(block);
      await seek(block, 1);
      const station = list.filter({ hasText: "station" }).first();
      if (size.touch) await station.tap(); else await station.hover();
      assert.equal(await block.locator(".sl-passage mark").first().innerText(), "station");
      assert.ok((await reading(block).innerText()).includes(await station.locator(".rk-score").innerText()), "the line gives the row's score");
      await fits(page);
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });

  test(`the model adds 162 terms, and one of them finds the passage at ${size.width}`, { skip: !local }, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, local!, path, 2);
      const block = find("salience", 1);
      const analyze = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      await run(block);
      assert.equal(analyze.count(), 3, "the passage, the guesses and the search");
      assert.match(await block.innerText(), /173 terms, 162 added/);
      const says = await told(block, 3);
      assert.ok(says[1].includes("162 terms that the passage doesn't contain") && says[1].includes("Of 9 guesses, 7 are right"), says[1]);
      assert.ok(says[2].includes("2.7484") && says[2].includes("not in the passage"), says[2]);
      const terms = await htmlTable(block.locator(".rk-table"));
      assert.deepEqual(terms[2], ["train", "3345", "1.6304", "3"]);
      assert.deepEqual(terms.find((t) => t[0] === "ferry")?.slice(2), ["0.8939", "added"]);
      await seek(block, 0);
      const train = block.locator(".rk-list tbody tr").filter({ hasText: "train" }).first();
      if (size.touch) await train.tap(); else await train.hover();
      assert.deepEqual(await block.locator(".sl-passage mark").allTextContents(), ["train", "train", "train"]);
      await fits(page);
      const command = await shownCommand(block);
      const grpc = process.env.TURBO_MANUAL_SPARSE_SERVER;
      if (grpc) {
        const result = await typedCommand(command, "salience", grpc, process.env.TURBO_E2E_BIN!);
        assert.match(result, /3345  1.6304  train  3/);
        assert.match(result, /5485  1.3319  \[added\]  0/);
        assert.match(result, /Search for ferry: 2.7484/);
      }
      // Play again: a guess of one's own that is right, one that is wrong, and one the vocabulary has no number for.
      const [guess, query] = [lineBoxes(block).first(), lineBoxes(block).nth(1)];
      await guess.fill("ferry, telescope, tidewater");
      await wantsWords(block, query);
      await run(block);
      assert.ok((await told(block, 3))[1].includes("Of 3 guesses, 1 is right: ferry"));
      await boxes(block).fill("東京駅と汽車 時間 駅。");
      await run(block);
      const unknown = (await htmlTable(block.locator(".rk-table"))).find((t) => t[1] === "100");
      assert.deepEqual(unknown?.slice(1), ["100", "0.8348", "4"], "characters the vocabulary lacks share one number");
      await guess.fill(Array.from({ length: 41 }, (_, i) => `w${i}`).join(" "));
      assert.ok((await refused(block)).includes("at most 40 guesses"));
      assert.deepEqual(errors, []);
    } finally { await browser.close(); }
  });
}

test("a reader who wants no motion sees the phrases by score at once", async () => {
  const browser = await chromium.launch();
  try { await still(browser, process.env.TURBO_E2E_URL!, path, 2, { name: "salience", frames: 2 }); } finally { await browser.close(); }
});
