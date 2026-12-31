import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, calls, firstScreen, htmlTable, lessonText, open, openLesson, run, seek, shownCommand, typedCommand } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, reading, still, told, walked, WINDOWS } from "./story-page.js";

const path = "/learn/integration/clients";
const LESSON = lessonText(path);
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";

test("the page and the client agree on one sentence and two, including UTF-8", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/potion-base-8M,device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    for (const size of WINDOWS) {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, stack.url, path, 1);
      const block = find("clients");
      const at = await firstScreen(page, block);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, String(at.bottom));
      const infer = calls(page, "inference.GRPCInferenceService/ModelInfer");
      const result = block.locator(".clients-result");
      if (size.touch) await block.locator("button.turbo-run").tap();
      else await block.locator("button.turbo-run").press("Enter");
      await result.waitFor();
      assert.equal(await result.innerText(), "potion-base-8M [1, 256] first -0.081742");
      const says = await told(block, 5);
      assert.ok(says[1].includes("1,024 bytes") && says[1].includes("[1, 256]"), says[1]);
      // The same four bytes in both orders: one is the number, the other is what a client prints that reads them backwards.
      const value = block.locator(".by-value");
      for (const [n, want] of [[3, "-0.081742"], [4, "7.373e+31"]] as const) {
        await seek(block, n);
        assert.equal(await value.innerText(), want);
        assert.ok(says[n].includes(want), says[n]);
      }
      const bytes = (await block.locator(".by-cells b").allTextContents()).join(" ");
      assert.ok(says[3].includes(bytes), `${bytes} in: ${says[3]}`);

      // What each byte is worth, by the keys and by pointing at the first and the last of them.
      LESSON.says("Make the first one higher by one and you don't see it, not even in the sixth place.");
      LESSON.says("Do that to the last one and -0.081742 becomes -0.326969, four times as much.");
      const picture = block.locator(".by-picture");
      const [first, last] = ["The first byte is 74. Make it one higher and you don't see it: -0.081742 again.", "The last byte is bd. Make it one higher and -0.081742 becomes -0.326969."];
      assert.equal((await walked(block, picture, "End")).trim(), last);
      for (const [n, want] of [[0, first], [3, last]] as const) {
        const cell = picture.locator(".by-cells b").nth(n);
        if (size.touch) await cell.tap();
        else await cell.hover();
        assert.equal((await reading(block).innerText()).trim(), want);
      }

      // Two rows: the second begins where the first one's 1,024 bytes end.
      await boxes(block).fill("Un café à Zürich.\nA red kite flew over the hill.");
      await run(block);
      const second = await result.innerText();
      assert.ok(second.startsWith("potion-base-8M [2, 256] first ") && !second.endsWith("-0.081742"));
      const rows = await htmlTable(block.locator(".rk-table"));
      assert.deepEqual(rows.map((r) => r[1]), ["0 to 1,023", "1,024 to 2,047"]);
      assert.equal(rows[1][2], "-0.081742");
      assert.ok((await told(block, 5))[1].includes("[2, 256]"));
      const read = await walked(block, block.getByRole("group", { name: "The row of each text" }));
      assert.ok(read.includes("Un café à Zürich."), read);
      assert.equal(infer.count(), 2);
      const cli = await typedCommand(await shownCommand(block), "clients", stack.grpc, process.env.TURBO_E2E_BIN!);
      assert.equal(cli.trim(), second);
      await fits(page);
      assert.deepEqual(errors, []);
      await page.close();
    }
    await still(browser, stack.url, path, 1, { name: "clients", frames: 5 });
  } finally { await browser.close(); await stack.close(); }
});

test("a name the server doesn't have is refused as the lesson says", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/potion-base-8M,device=cpu,sessions=1`] });
  try {
    lessonText(path).says("status `NOT_FOUND` and the name you gave");
    const command = "cargo run -p turbo-manual-examples --example clients -- --model 'potion-base-9M' --text 'A red kite flew over the hill.'";
    await assert.rejects(typedCommand(command, "clients", stack.grpc, process.env.TURBO_E2E_BIN!), /NOT_FOUND: TURBO_E_BUNDLE_NOT_FOUND: no model potion-base-9M/);
  } finally { await stack.close(); }
});
