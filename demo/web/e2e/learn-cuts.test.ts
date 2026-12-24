// The lesson "Chunking as an exact optimization" in a real browser
// against the runner's own server (scripts/e2e-web.sh). Its tiny test
// models have a window of 62 tokens, and both of the lesson's blocks ask
// for chunks of at most 64, so the server refuses both calls: these tests
// hold how the page opens, what it sends and how it shows that refusal.
// One test serves the page with a budget of 24 instead, under the window:
// the tiny model adds 2 tokens to every chunk, and both figures count them.
// How the figures behave and the lesson's numbers need the real model,
// and are held in learn-cuts-figures.test.ts and learn-cuts-numbers.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import { boxes, calls, failedWith, lessonText, message, offered, open, openLesson, press, status, type Find, type Opened } from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const PATH = "/learn/chunking/exact-cuts";
const LESSON = lessonText(PATH);
const METHOD = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";
/** The paragraphs of the lesson's blocks, one `text:` line each, and the budget they ask for. */
const TEXTS = LESSON.runs[0].lines.get("text") ?? [];
const MAX = LESSON.runs[0].lines.get("max-tokens")?.[0] ?? "";

interface Blocks {
  cuts: Locator;
  solve: Locator;
}

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onLesson(o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find: Find = await openLesson(page, BASE, PATH, 2);
    await body(page, { cuts: find("cuts"), solve: find("solve") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

test("the lesson's two blocks are run cuts and run solve, with the same four paragraphs and the same budget", () => {
  assert.deepEqual(
    LESSON.runs.map((r) => r.name),
    ["cuts", "solve"],
  );
  assert.equal(TEXTS.length, 4);
  LESSON.says("retold in four paragraphs, one on each line.");
  for (const r of LESSON.runs) {
    assert.deepEqual(r.lines.get("text"), TEXTS, `the paragraphs of run ${r.name}`);
    assert.deepEqual(r.lines.get("max-tokens"), ["64"], `the budget of run ${r.name}`);
    assert.equal(r.lines.get("model"), undefined, `run ${r.name} names no model`);
  }
});

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the chunking lesson opens with its two run blocks on and no error (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, { cuts, solve }) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Chunking as an exact optimization");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 2);
        for (const block of [cuts, solve]) {
          assert.equal(await block.getAttribute("data-turbo-live"), "on");
          assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
          // Neither block names a model, and the runner serves several embedding models: each block offers them.
          assert.ok((await offered(block)).length >= 2, "a Model menu with the served models");
        }
      });
    });
  }
}

test("the first Run button is on the first screen at 1280 by 800, above the block's box", async () => {
  await onLesson({ width: 1280, height: 800 }, async (page, { cuts }) => {
    // The line that lists the server's devices is as long as the machine's own names, so it is taken out
    // and given the room two lines of it need, as lesson 5's test does.
    const devices = page.locator(".lesson-server");
    await devices.waitFor();
    const two = await devices.evaluate((d) => {
      const line = parseFloat(getComputedStyle(d).lineHeight) || 22;
      (d as HTMLElement).style.display = "none";
      return 2 * line + 24;
    });
    const button = await cuts.locator("button.turbo-run").boundingBox();
    if (!button) throw new Error("the first Run button has no box");
    const [top, high] = await page.evaluate(() => [window.scrollY, window.innerHeight]);
    assert.equal(top, 0);
    assert.ok(button.y >= 0 && button.y + button.height + two <= high, `the first Run button runs from ${button.y} to ${button.y + button.height} px, with ${two} px for the devices' line, in a window ${high} px high`);
    const box = await boxes(cuts).boundingBox();
    if (!box) throw new Error("the box has no box");
    assert.ok(button.y + button.height <= box.y, `the Run button ends at ${button.y + button.height} px and the box starts at ${box.y} px`);
  });
});

test("each block's box holds the lesson's four paragraphs, one a line", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { cuts, solve }) => {
    for (const block of [cuts, solve]) {
      assert.equal(await boxes(block).count(), 1);
      assert.equal(await boxes(block).inputValue(), TEXTS.join("\n"));
    }
  });
});

for (const which of ["cuts", "solve"] as const) {
  test(`Run on the ${which} block shows the server's refusal of a budget over the tiny model's window in plain words, draws nothing, and can run again`, async () => {
    await onLesson({ width: 1280, height: 900 }, async (page, blocks) => {
      const block = blocks[which];
      const sent = calls(page, METHOD);
      for (let round = 1; round <= 2; round++) {
        await press(block);
        assert.equal(sent.count(), round, "Run sends one call");
        const said = (await status(block).textContent()) ?? "";
        assert.match((await status(block).getAttribute("class")) ?? "", /turbo-error/);
        // The status as gRPC names it and the server's own message, then one plain sentence.
        const code = (await failedWith(block).textContent()) ?? "";
        assert.match(code, /^INVALID_ARGUMENT: .*\b64\b.*\b62 tokens\b/, `the call failed with: ${code}`);
        // The plain sentence names the budget and the window, with no code of the server's in front of it.
        assert.ok(!said.startsWith("This block could not make its call"), `the status: ${said}`);
        assert.match(said, /\b64\b.*\b62\b/, `the status names the budget and the window: ${said}`);
        assert.ok(!/TURBO_E_|field \d+/.test(said), `the status is not in plain words: ${said}`);
        assert.match(said, /^[A-Z].*\.$/, "a sentence");
        assert.equal(await block.locator(".turbo-answer svg, .turbo-answer table, .turbo-answer .turbo-clock").count(), 0, "nothing is drawn");
        assert.equal(await block.locator("button.turbo-run").isDisabled(), false, "Run is usable again");
      }
    });
  });
}

test("Show the call lists the request the lesson describes, and the request sent joins the paragraphs with a blank line", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { cuts, solve }) => {
    for (const block of [cuts, solve]) {
      const model = (await offered(block))[0];
      await block.locator("details.turbo-call summary").click();
      await block.locator("table.turbo-fields tr td").first().waitFor();
      const fields = new Map(
        await block.locator("table.turbo-fields tr").evaluateAll((rows) => rows.slice(1).map((r) => [r.children[0]?.textContent ?? "", r.children[2]?.textContent ?? ""] as [string, string])),
      );
      assert.match((await block.locator(".turbo-call-body p code").first().textContent()) ?? "", /AnalysisService\/AnalyzeDocumentProgressive$/);
      assert.equal(fields.get("profile"), '"default-v1"');
      LESSON.says("The profile in this lesson, `default-v1`, uses structure alone.");
      assert.equal(fields.get("chunk_budget"), `{max_tokens: ${MAX}}`);
      assert.equal(fields.get("model"), `"${model}"`);
      assert.equal(fields.get("typed_result"), "{}");
      const shown = fields.get("text") ?? "";
      assert.ok(shown.startsWith(`"${TEXTS[0].slice(0, 40)}`), `the text field: ${shown}`);
      // What the panel shortens, the request carries whole: the four paragraphs, a blank line between two.
      const sent = calls(page, METHOD);
      await press(block);
      assert.equal(sent.count(), 1);
      const request = fromBinary(AnalyzePipelineRequestSchema, message(sent.bodies[0], true));
      assert.equal(request.text, TEXTS.join("\n\n"));
      assert.equal(request.profile, "default-v1");
      assert.equal(request.chunkBudget?.maxTokens, Number(MAX));
      assert.equal(request.model, model);
      assert.ok(request.typedResult, "the typed projection is asked for");
    }
  });
});

test("an empty box turns Run off and says why, and the lesson's own paragraphs turn it on again", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { cuts, solve }) => {
    for (const block of [cuts, solve]) {
      const box = boxes(block);
      await box.fill("");
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
      assert.equal(await status(block).textContent(), "Write at least one line to run.");
      await box.fill("  \n   ");
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true, "a box of spaces is empty");
      await block.locator("button.turbo-reset").click();
      assert.equal(await box.inputValue(), TEXTS.join("\n"));
      assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
    }
  });
});

/**
 * The lesson with both blocks asking for chunks of at most `max` tokens,
 * under the tiny model's window of 62: the page as served, with each
 * block's `max-tokens` setting changed on its way to the browser.
 */
async function onBudget(max: number, o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    await page.route(`**${PATH}`, async (route) => {
      const served = await route.fetch();
      const html = (await served.text()).replaceAll(`data-set-max-tokens="${MAX}"`, `data-set-max-tokens="${max}"`);
      await route.fulfill({ response: served, body: html });
    });
    const find: Find = await openLesson(page, BASE, PATH, 2);
    await body(page, { cuts: find("cuts"), solve: find("solve") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

test("on a model that adds 2 tokens to every chunk, both figures play in full at a budget of 24 and agree with the server", async () => {
  await onBudget(24, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cuts, solve }) => {
    await press(cuts);
    await cuts.locator(".turbo-answer .turbo-stage .turbo-clock").waitFor();
    const counter = cuts.locator(".turbo-clock .turbo-frame");
    assert.equal(await counter.textContent(), "Frame 6 of 6", "all six frames, not the server's chunks alone");
    const said = (await cuts.locator(".turbo-stage > p.turbo-says[role=status]").textContent()) ?? "";
    assert.ok(!said.includes("shows only the server's"), said);
    // The budget's frame says what the model adds.
    await cuts.locator(".turbo-clock input[type=range]").fill("1");
    assert.match((await cuts.locator(".turbo-stage > p.turbo-says[role=status]").textContent()) ?? "", /The model adds 2 tokens of its own to every chunk, so the sentences of a chunk may have 22\.$/);
    // Each chunk counts the 2 in its tokens, and a reading says so; the server's answer at the run's budget is the page's.
    const table = cuts.locator('.turbo-cut-tables > .turbo-scroll[aria-label="Optimal chunking, chunk by chunk"]');
    assert.match((await table.locator("caption").textContent()) ?? "", /^Optimal chunking at a budget of 24: total cost \d+\. The tokens of a chunk include the 2 the model adds to it\.$/);
    await table.focus();
    await page.keyboard.press("ArrowDown");
    assert.match((await cuts.locator(".turbo-stage > p.turbo-pointed").textContent()) ?? "", /^Optimal chunking, chunk 1: sentences? [\d to]+, (\d+) tokens \((\d+) of its sentences and 2 the model adds to every chunk\)/);
    assert.match((await cuts.locator("p.turbo-cut-asked").textContent()) ?? "", /^At a budget of 24 the server splits the text in \d+ places, for a total of \d+: the same as the page\.$/);
    // Asked at another budget, the server gives the page's chunks.
    await cuts.locator(".turbo-cut-dials input[type=number]").fill("30");
    await cuts.locator("button.turbo-cut-ask").click();
    await page.waitForFunction(() => !(document.querySelector("p.turbo-cut-asked")?.textContent ?? "Asking").startsWith("Asking"));
    assert.match((await cuts.locator("p.turbo-cut-asked").textContent()) ?? "", /^At a budget of 30 the server splits the text .*, for a total of \d+: the same as the page\.$/);
    // The second figure fills its table, n + 3 frames, with the 2 tokens counted too.
    await press(solve);
    await solve.locator(".turbo-answer .turbo-stage .turbo-clock").waitFor();
    const n = await solve.locator("table.turbo-solve-table tbody tr").count();
    assert.ok(n > 1);
    assert.equal(await solve.locator(".turbo-clock .turbo-frame").textContent(), `Frame ${n + 3} of ${n + 3}`);
    assert.ok(!((await solve.locator(".turbo-answer").textContent()) ?? "").includes("shows only the server's"));
  });
});
