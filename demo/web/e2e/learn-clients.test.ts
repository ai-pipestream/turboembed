import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, open, openLesson, run, shownCommand, typedCommand, widths } from "./lesson-page.js";
import { Stack } from "./stack.js";

const path = "/learn/integration/clients";
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";

test("the page and the client agree on one sentence and two, including UTF-8", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/potion-base-8M,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[390, 844], [1280, 800]]) {
      const errors: string[] = [];
      const page = await open(browser, { width, height, touch: width === 390, colorScheme: width === 390 ? "dark" : "light" }, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("clients");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const infer = calls(page, "inference.GRPCInferenceService/ModelInfer");
      const result = block.locator(".clients-result");
      if (width === 390) await block.locator("button.turbo-run").tap();
      else await block.locator("button.turbo-run").press("Enter");
      await result.waitFor();
      assert.equal(await result.innerText(), "potion-base-8M [1, 256] first -0.081742");
      await boxes(block).fill("Un café à Zürich.\nA red kite flew over the hill.");
      await run(block, ".clients-result");
      const second = await result.innerText();
      assert.ok(second.startsWith("potion-base-8M [2, 256] first ") && !second.endsWith("-0.081742"));
      assert.equal(infer.count(), 2);
      const cli = await typedCommand(await shownCommand(block), "clients", stack.grpc, process.env.TURBO_E2E_BIN!);
      assert.equal(cli.trim(), second);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner);
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally { await browser.close(); await stack.close(); }
});
