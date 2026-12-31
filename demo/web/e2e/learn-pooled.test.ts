// The words in the repeated sentence stay the same in both readings.
import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Locator } from "playwright";
import { ModelInferRequestSchema } from "../src/gen/open_inference_grpc_pb.js";
import { boxes, calls, firstScreen, htmlTable, lineBoxes, message, open, openLesson, press, run, seek, shownCommand, typedCommand } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, heldBack, reading, refused, still, told, walked, wantsWords, WINDOWS } from "./story-page.js";

const path = "/learn/chunking/single-pass-vectors";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";

test("without MiniLM the cuts and both sets of scores remain readable", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 2);
    for (const nth of [0, 1]) await heldBack(find("pooled", nth), "Follow Setting up below to import MiniLM");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

/** The numbers of the chunks the figure marks now. */
const marked = (block: Locator): Promise<number[]> =>
  block.locator(".pw-chunk").evaluateAll((all) => all.flatMap((c, i) => (c.classList.contains("paired") ? [i + 1] : [])));

test("a question finds another chunk first, and one window changes six pairs", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/all-minilm-l6-v2,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const size of WINDOWS) {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, stack.url, path, 2);
      const asked = find("pooled");
      const at = await firstScreen(page, asked);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      await run(asked);
      const says = await told(asked, 2);
      assert.ok(says[1].includes("from place 2 to first"), says[1]);
      for (const [n, first] of ["Kiouni was an elephant.", "He cost two thousand pounds."].entries()) {
        await seek(asked, n);
        assert.equal(await asked.locator(".rk-list tbody tr").first().locator(".rk-words").innerText(), first);
      }
      const places = (await htmlTable(asked.locator(".rk-table"))).map((r) => r.slice(1).map((c) => c.slice(-4)));
      assert.deepEqual(places, [["(#1)", "(#2)"], ["(#2)", "(#1)"], ["(#4)", "(#4)"], ["(#3)", "(#3)"]]);
      const cli = await typedCommand(await shownCommand(asked), "pooled", stack.grpc, process.env.TURBO_E2E_BIN!);
      for (const cells of (await htmlTable(asked.locator(".rk-table"))).slice(0, 2)) assert.ok(cells.slice(1).every((c) => cli.includes(c)), cli);
      await wantsWords(asked, lineBoxes(asked).first());

      const block = find("pooled", 1);
      const analysis = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      const project = calls(page, "turbo.result.v1.AnalysisService/ProjectChunks");
      const infer = calls(page, "inference.GRPCInferenceService/ModelInfer");
      await run(block);
      assert.deepEqual([analysis.count(), project.count()], [1, 1]);
      const requests = infer.bodies.map((b) => fromBinary(ModelInferRequestSchema, message(b, false)));
      assert.deepEqual(requests.map((r) => r.inputs[0].shape[0]), [4n]);
      assert.match(await block.innerText(), /23 pieces in one window, 4 chunks/);
      const five = await told(block, 5);
      assert.ok(five[0].includes("1.0000") && five[2].includes("one pass gives 4 vectors"), five.join(" / "));
      // The pair of equal sentences is marked where the figure talks about it, and the pair that moved most at the end.
      await seek(block, 3);
      assert.deepEqual(await marked(block), [2, 4]);
      await seek(block, 4);
      assert.deepEqual(await marked(block), [1, 3]);
      const rows = await htmlTable(block.locator(".pooled-result table"));
      assert.equal(rows.length, 6);
      // Allow one unit in the last displayed place for the contextual cosine.
      // Apart compares two identical rows and must still print exactly 1.0000.
      assert.equal(rows[4][1], "1.0000");
      assert.match(rows[4][2], /^0\.977[567]$/);
      const pairs = block.getByRole("group", { name: "The cosine of each pair of chunks" });
      await pairs.focus();
      await pairs.press("End");
      await pairs.press("ArrowUp");
      assert.deepEqual(await marked(block), [2, 4], "the pair of the row walked to");
      assert.ok((await reading(block).innerText()).includes("1.0000 apart"));
      await pairs.press("Escape");
      assert.deepEqual(await marked(block), [1, 3]);
      const read = await walked(block, block.locator(".pw-window"), "ArrowRight");
      assert.ok(read.startsWith("Chunk 1,") && read.includes("6 pieces"), read);
      await fits(page);

      const original = await boxes(block).inputValue();
      await boxes(block).fill("One chunk.");
      const why = await refused(block);
      assert.deepEqual([analysis.count(), project.count(), infer.count()], [2, 1, 1]);
      assert.match(why, /This run failed. Use a document that makes two to eight/);
      assert.ok(!why.includes("nothing was sent"));
      // Two chunks have one pair, and none of the words are the same.
      await boxes(block).fill("The bank approved a loan. We left the bank.");
      await run(block);
      assert.equal((await htmlTable(block.locator(".pooled-result table"))).length, 1);
      await boxes(block).fill(original);
      await press(block);
      assert.equal(await block.locator(".pw-chunk").count(), 4);
      assert.deepEqual(errors, []);
      await page.close();
    }
    await still(browser, stack.url, path, 2, { name: "pooled", nth: 1, frames: 5 });
  } finally {
    await browser.close();
    await stack.close();
  }
});
