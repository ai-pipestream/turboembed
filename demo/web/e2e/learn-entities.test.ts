// The rules always run. The other two ways follow the server's advertised
// steps. A local package is optional and is never fetched by the test.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Locator } from "playwright";
import { boxes, calls, firstScreen, htmlTable, lineBoxes, narration, open, openLesson, press, run, seek, shownCommand, typedCommand } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { fits, heldBack, refused, told, walked, WINDOWS } from "./story-page.js";

const PATH = "/learn/entities/three-ways";
const TAGGER = process.env.TURBO_E2E_WNUT17_MINILM;
const HEAD = `name=wnut17-minilm,bundle=${TAGGER},device=cpu,sessions=1`;
const GLINER = process.env.TURBO_E2E_GLINER_SMALL_21;
const OPEN = `name=gliner-small,bundle=${GLINER},device=cpu,sessions=1`;
const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";

/** What the lane of way `w` marks: each mark's words, without its label. */
const marks = (block: Locator, w: number): Promise<string[]> =>
  block.locator(".wy-lane").nth(w).locator("mark").evaluateAll((all) => all.map((m) => m.firstChild?.textContent ?? ""));

test("without either model the rules answer, and the page names the two that are missing", async () => {
  const browser = await chromium.launch();
  try {
    for (const size of WINDOWS) {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, BASE, PATH, 2);
      const block = find("entities");
      const at = await firstScreen(page, block);
      assert.ok(at.scrollY === 0 && at.top >= 0 && at.bottom + at.room <= at.high, JSON.stringify(at));
      await run(block);
      const lanes = await block.locator(".wy-name").allTextContents();
      assert.equal(lanes.filter((l) => l.includes("no model loaded")).length, 2, lanes.join(" / "));
      // One way has nothing to be compared with, so there is no frame that compares.
      const says = await told(block, 3);
      assert.ok(says[1].includes("no model for it") && says[2].includes("no model for it"), says[1]);
      assert.ok(says[0].includes("“October 2, 1872” (date)") && says[0].includes("“£2,000” (money)"), says[0]);
      assert.deepEqual(await marks(block, 0), ["October 2, 1872", "£2,000"]);
      await fits(page);
      await boxes(block).fill("He walked.");
      await run(block);
      assert.deepEqual(await marks(block, 0), []);
      await heldBack(find("entities", 1), "GLiNER");
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally {
    await browser.close();
  }
});

test("three ways read one text, and only the one with your labels calls the elephant a vehicle", { skip: !TAGGER || !GLINER }, async () => {
  const stack = await Stack.start({ models: [HEAD, OPEN] });
  const browser = await chromium.launch();
  try {
    for (const size of WINDOWS) {
      const errors: string[] = [];
      const page = await open(browser, size, errors);
      const find = await openLesson(page, stack.url, PATH, 2);
      const block = find("entities");
      const analyze = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
      await run(block);
      assert.equal(analyze.count(), 3, "a call for each way");
      const says = await told(block, 4);
      assert.ok(says[1].includes("“Phileas Fogg” (person)"), says[1]);
      assert.ok(says[3].includes("5 things found, none of them by all 3") && says[3].includes("nobody marks “Fogg”"), says[3]);
      assert.deepEqual(await marks(block, 1), ["Phileas Fogg"]);
      assert.deepEqual(await marks(block, 2), ["Phileas Fogg", "London", "October 2, 1872", "Bombay", "2,000"]);
      const table = block.locator(".rk-table");
      assert.deepEqual(await htmlTable(table), [
        ["Phileas Fogg", "missed", "person", "person"],
        ["London", "missed", "missed", "city"],
        ["October 2, 1872", "date", "missed", "date"],
        ["Bombay", "missed", "missed", "city"],
        ["£2,000", "money", "missed", "price, only “2,000”"],
      ]);
      const read = await walked(block, block.getByRole("group", { name: "What each way made of each name" }));
      assert.ok(read.includes("Phileas Fogg"), read);
      // Pointing at a name lights it in every lane that has it.
      const name = block.locator(".wy-lane").nth(1).locator("mark");
      if (size.touch) await name.tap();
      else await name.hover();
      assert.equal(await block.locator(".wy-lane mark.lit").count(), 2);
      await fits(page);
      const out = await typedCommand(await shownCommand(block), "entities", stack.grpc, process.env.TURBO_E2E_BIN!);
      for (const way of ["turbo-namefind:rule-entities", "wnut17-minilm", "gliner-small"]) assert.ok(out.includes(`${way} (UTF-8 bytes)`), out);

      // One way alone is one picture, with no clock.
      const alone = find("entities", 1);
      await press(alone);
      assert.equal(await alone.locator(".turbo-clock").count(), 0);
      assert.ok(((await narration(alone).textContent()) ?? "").includes("“elephant” (vehicle)"));
      assert.deepEqual(await marks(alone, 0), ["Phileas Fogg", "2,000", "elephant"]);
      await lineBoxes(alone).fill("person,");
      assert.ok((await refused(alone)).includes("Give a label on each side of a comma"));
      assert.deepEqual(errors, []);
      await page.close();
    }
    // No motion: the comparison opens on its last frame.
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844, reducedMotion: "reduce" }, errors);
    const block = (await openLesson(page, stack.url, PATH, 2))("entities");
    await run(block);
    assert.ok(((await narration(block).textContent()) ?? "").includes("5 things found"));
    assert.equal(await block.locator(".wy-lane.wy-later").count(), 0, "all three lanes are there");
    await seek(block, 0);
    assert.equal(await block.locator(".wy-lane.wy-later").count(), 2);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await stack.close();
  }
});
