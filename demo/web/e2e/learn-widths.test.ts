// The optional live run needs the model whose rankings the lesson quotes.
import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium } from "playwright";
import { ModelInferRequestSchema } from "../src/gen/open_inference_grpc_pb.js";
import { BUSY_LOG, boxes, calls, firstScreen, lineBoxes, message, open, openLesson, press, run, status, taken, widths } from "./lesson-page.js";
import { Stack } from "./stack.js";

const path = "/learn/vectors/prompts-pooling-widths";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const INFER = "inference.GRPCInferenceService/ModelInfer";

test("a workbench without the two widths explains what to load and shows the static comparison", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const find = await openLesson(page, process.env.TURBO_E2E_URL!, path, 1);
    const block = find("widths");
    assert.equal(await block.getAttribute("data-turbo-live"), "off");
    assert.match(await block.innerText(), /query prompt and widths 768 and 256/);
    assert.ok(await block.locator("img").evaluate((e) => (e as HTMLImageElement).naturalWidth > 0));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("Snowflake on CPU: six inference requests, independent rankings, keyboard and ties", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/snowflake-arctic-embed-m-v1.5,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[1280, 800], [390, 844]]) {
      const errors: string[] = [];
      const page = await open(browser, { width, height, colorScheme: width === 390 ? "dark" : "light" }, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("widths");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      // On the second page the server is busy at the second call, once.
      let nth = 0;
      if (width === 390) await page.route(`**/${INFER}`, (route) => (++nth === 2
        ? route.fulfill({ status: 503, json: { code: "unavailable", message: "TURBO_E_BUSY: every session of the model is in use" } })
        : route.continue()));
      const infer = taken(page, INFER);
      const meta = calls(page, "inference.GRPCInferenceService/ModelMetadata");
      await run(block, ".widths-result");
      assert.equal(meta.count(), 1);
      const { bodies, busy } = await infer();
      assert.ok(width !== 390 || busy > 0, "the second page met a busy server");
      const requests = bodies.map((b) => fromBinary(ModelInferRequestSchema, message(b, false)));
      assert.deepEqual(requests.map((r) => r.inputs[0].shape[0]), [5n, 1n, 4n, 1n, 4n, 1n]);
      assert.deepEqual(requests.map((r) => r.parameters.output_dim.parameterChoice.value), [768n, 768n, 256n, 256n, 768n, 768n]);
      for (const [i, r] of requests.entries()) {
        const param = (k: string) => r.parameters[k].parameterChoice.value;
        assert.equal(param("prompt_role"), i % 2 ? "PROMPT_QUERY" : "PROMPT_NONE");
        assert.equal(param("pooling"), i < 4 ? "POOLING_CLS" : "POOLING_MEAN");
        assert.equal(param("truncate"), "TRUNCATE_NONE");
        assert.equal(param("normalize"), "NORMALIZE_L2");
      }
      assert.ok((await status(block).innerText()).includes(`6 inference calls completed in ${6 + busy} attempts`), "the page counts what it sent again");
      const ship = await block.locator(".widths-result tbody tr").first().locator("td").allTextContents();
      assert.deepEqual(ship.map((c) => c.slice(-4)), ["(#2)", "(#1)", "(#1)", "(#2)"]);
      assert.ok(Math.abs(Number.parseFloat(ship[1]) - 0.4603) < 0.0002);
      const mean = block.getByRole("button", { name: "Mean 768" });
      await mean.press("Enter");
      const fit = await block.locator(".widths-scroll").evaluate((e) => e.scrollWidth <= e.clientWidth && e.scrollLeft === 0);
      assert.ok(fit, "the passage and all four comparisons fit together");
      assert.match(await block.locator(".widths-read").innerText(), /train/);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `${wide} > ${inner}`);
      await lineBoxes(block).fill("Who crossed?");
      await boxes(block).fill("Fogg sailed.\nFogg sailed.");
      await run(block, ".widths-result");
      assert.equal(await block.locator(".widths-result td.best").count(), 8);
      assert.match(await block.locator(".widths-read").innerText(), /Tied/);
      const busyLines = async () => Array<string>((await infer()).busy).fill(BUSY_LOG);
      assert.deepEqual(errors, await busyLines());
      await boxes(block).fill("a ".repeat(540) + "ship\n" + "a ".repeat(540) + "train");
      await press(block);
      assert.match(await block.innerText(), /CAPACITY|too long|exceed/i);
      assert.equal(await block.locator(".widths-result").count(), 0);
      assert.deepEqual(errors, [...await busyLines(), "console: Failed to load resource: the server responded with a status of 400 (Bad Request)"]);
      await page.close();
    }
  } finally {
    await browser.close();
    await stack.close();
  }
});
