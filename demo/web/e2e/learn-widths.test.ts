// The optional live run needs the model whose rankings the lesson quotes.
import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium } from "playwright";
import { ModelInferRequestSchema } from "../src/gen/open_inference_grpc_pb.js";
import { BUSY_LOG, boxes, calls, firstScreen, htmlTable, lineBoxes, message, open, openLesson, run, seek, status, taken } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, heldBack, refused, still, told, walked, WINDOWS } from "./story-page.js";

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
    await heldBack(block, "query prompt and widths 768 and 256");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("Snowflake on CPU: six inference requests, independent rankings, keyboard and ties", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/snowflake-arctic-embed-m-v1.5,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const size of WINDOWS) {
      const { width } = size;
      const errors: string[] = [];
      const page = await open(browser, size, errors);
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
      await run(block);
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
      const says = await told(block, 4);
      // The prompt puts the ship first, a third of the numbers keeps it there, and mean pooling gives the lead back.
      for (const [n, first] of ["The train", "Fogg sailed", "Fogg sailed", "The train"].entries()) {
        await seek(block, n);
        assert.ok(says[n].includes(`“${first}`) && says[n].includes("ahead of the next"), says[n]);
        assert.ok((await block.locator(".rk-list tbody tr").first().innerText()).includes(first), `frame ${n + 1} lists ${first} first`);
      }
      const table = block.locator(".rk-table");
      const [ship] = await htmlTable(table);
      assert.deepEqual(ship.slice(1).map((c) => c.slice(-4)), ["(#2)", "(#1)", "(#1)", "(#2)"]);
      assert.ok(Math.abs(Number.parseFloat(ship[2]) - 0.4603) < 0.0002, ship[2]);
      const read = await walked(block, block.locator(".rk-list"));
      for (const cell of ship.slice(1)) assert.ok(read.includes(cell.slice(0, 6)) || !read.includes("Fogg sailed"), `${read} has ${cell}`);
      await fits(page);
      await lineBoxes(block).fill("Who crossed?");
      await boxes(block).fill("Fogg sailed.\nFogg sailed.");
      await run(block);
      assert.ok((await htmlTable(table)).flatMap((r) => r.slice(1)).every((c) => c.endsWith("(#1)")), "two equal passages share first place");
      const busyLines = async () => Array<string>((await infer()).busy).fill(BUSY_LOG);
      assert.deepEqual(errors, await busyLines());
      await boxes(block).fill("a ".repeat(540) + "ship\n" + "a ".repeat(540) + "train");
      assert.match(await refused(block), /CAPACITY|too long|exceed/i);
      assert.deepEqual(errors, [...await busyLines(), "console: Failed to load resource: the server responded with a status of 400 (Bad Request)"]);
      await page.close();
    }
    await still(browser, stack.url, path, 1, { name: "widths", frames: 4 });
  } finally {
    await browser.close();
    await stack.close();
  }
});
