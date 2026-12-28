// The words in the repeated sentence stay the same in both readings.
import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium } from "playwright";
import { ModelInferRequestSchema } from "../src/gen/open_inference_grpc_pb.js";
import { boxes, calls, firstScreen, message, open, openLesson, press, run, widths } from "./lesson-page.js";
import { Stack } from "./stack.js";

const path = "/learn/chunking/single-pass-vectors";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";

test("without MiniLM the cuts and both sets of scores remain readable", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("pooled");
    assert.equal(await block.getAttribute("data-turbo-live"), "off");
    assert.match(await block.innerText(), /Follow Setting up below to import MiniLM/);
    assert.ok(await block.locator("img").evaluate((e) => (e as HTMLImageElement).naturalWidth > 0));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("one window and four independent rows compare exactly the same six pairs", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/all-minilm-l6-v2,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const errors: string[] = [];
      const page = await open(browser, { width, height, colorScheme: width === 390 ? "dark" : "light" }, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("pooled");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const analysis = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      const project = calls(page, "turbo.result.v1.AnalysisService/ProjectChunks");
      const infer = calls(page, "inference.GRPCInferenceService/ModelInfer");
      await run(block, ".pooled-result");
      assert.equal(analysis.count(), 1);
      assert.equal(project.count(), 1);
      const requests = infer.bodies.map((b) => fromBinary(ModelInferRequestSchema, message(b, false)));
      assert.deepEqual(requests.map((r) => r.inputs[0].shape[0]), [4n]);
      assert.match(await block.innerText(), /23 pieces in one window, 4 chunks/);
      assert.equal(await block.locator("tbody tr").count(), 6);
      const scores = await block.locator("tbody tr").nth(4).locator("td").allInnerTexts();
      // Allow one unit in the last displayed place for the contextual cosine.
      // Apart compares two identical rows and must still print exactly 1.0000.
      assert.equal(scores.length, 2);
      assert.match(scores[0], /^0\.977[567]$/);
      assert.equal(scores[1], "1.0000");
      const rows = block.getByRole("region", { name: "Chunk pairs" });
      await rows.press("End");
      await rows.press("ArrowUp");
      assert.deepEqual(await block.locator(".paired strong").allTextContents(), ["2", "4"]);
      await rows.press("Escape");
      assert.equal(await block.locator(".paired").count(), 0);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `${wide} > ${inner}`);
      const original = await boxes(block).inputValue();
      await boxes(block).fill("One chunk.");
      await press(block);
      assert.equal(analysis.count(), 2);
      assert.equal(project.count(), 1);
      assert.equal(infer.count(), 1);
      assert.match(await block.innerText(), /This run failed. Use a document that makes two to eight/);
      assert.ok(!(await block.innerText()).includes("nothing was sent"));
      assert.equal(await block.locator(".pooled-result").count(), 0);
      await boxes(block).fill(original);
      await run(block, ".pooled-result");
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally {
    await browser.close();
    await stack.close();
  }
});
