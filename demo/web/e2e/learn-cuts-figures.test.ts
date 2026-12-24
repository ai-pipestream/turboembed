// How the two figures of the lesson "Chunking as an exact optimization"
// behave, on the real model the lesson names: a stack of each test's
// own serves potion-base-8M from the folder TURBO_E2E_LESSON_BUNDLES
// names (the runner's tiny models hold too few tokens a window for the
// lesson's budget of 64, see learn-cuts.test.ts). The clocks, the keys,
// the pointer and a finger, the budget slider and its calls, the rules
// every way of splitting keeps, a text the page's own calculation does
// not cover, and a phone's width. The lesson's numbers are held in
// learn-cuts-numbers.test.ts.
// Without the folder these tests are skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator } from "playwright";
import { boxes, calls, clockButton, counter, frameCount, narration, narrations, pointed, run, scrolled, scrubber, seek, status, tabStops, ticked } from "./lesson-page.js";
import {
  askButton,
  askServer,
  asked,
  budget,
  candidates,
  captionTotal,
  cellOf,
  cells,
  chunksOf,
  cutTable,
  entries,
  MAX,
  METHOD,
  note,
  onLesson,
  ROWS,
  sentenceOf,
  sentenceReadings,
  serverTable,
  settled,
  slider,
  span,
  splitsOf,
  strip,
  footOf,
  numberBox,
  tableBox,
  TEXTS,
  walked,
  type TableChunk,
} from "./cuts-page.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];

/** The frames of `run cuts` (viz/cutstory.ts): the text, the budget, the boundary costs, greedy chunking, the size penalty, optimal chunking. */
const CUTS_FRAMES = 6;
/** The frames where the page's calculation does not cover the text: the text, the budget, the boundary costs, the server's chunks. */
const SERVER_FRAMES = 4;
/** The lesson's text as the box holds it, and as one paragraph. */
const STORY = TEXTS.join("\n");
const ONE_LINE = TEXTS.join(" ");
/**
 * A text in two sections, each a heading and a paragraph: the server
 * splits each section separately, which the page's calculation does not
 * do, so both blocks show only the server's chunks.
 */
const SECTIONS = ["# India", TEXTS[3], "# Suez", TEXTS[2]].join("\n");
/** What both blocks say about a text of two sections or more (SECTIONS_ONLY in viz/cutstory.ts); `run cuts` goes on to say where the text is split. */
const SECTIONS_ONLY = "This text has more than one section. The server splits each section separately, so this figure shows only the server's chunks.";

/** The line under the slider once the server has answered at `max` with the page's own chunks. */
const sameAt = (max: number): RegExp => new RegExp(`^At a budget of ${max} the server (?:splits the text after sentences? [\\d, and]+|keeps the whole text in one chunk), for a total of \\d+: the same as the page\\.$`);

/** Replaces a block's box and runs it; `drawn` is what the answer draws, its clock unless said. */
async function runText(block: Locator, text: string, drawn?: string): Promise<void> {
  await boxes(block).fill(text);
  await run(block, drawn);
}

/** The narration is a status, never empty, and never the same in two frames running. */
function varied(said: string[]): void {
  said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
  for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
}

/** The clock plays by itself; Pause holds it; Step, Back and the scrubber move one frame at a time. */
async function clockWorks(block: Locator, frames: number): Promise<void> {
  const play = clockButton(block, "play");
  assert.equal(await play.textContent(), "Pause", "it plays after Run");
  assert.equal(await counter(block).textContent(), `Frame 1 of ${frames}`);
  assert.equal(await ticked(block, `Frame 1 of ${frames}`, 20000), `Frame 2 of ${frames}`);
  await play.click();
  assert.equal(await play.textContent(), "Play");
  const paused = (await counter(block).textContent()) ?? "";
  await block.page().waitForTimeout(4000);
  assert.equal(await counter(block).textContent(), paused, "paused, the clock stays");
  await seek(block, 2);
  await clockButton(block, "step").click();
  assert.equal(await counter(block).textContent(), `Frame 4 of ${frames}`);
  await clockButton(block, "back").click();
  await clockButton(block, "back").click();
  assert.equal(await counter(block).textContent(), `Frame 2 of ${frames}`);
  await seek(block, 0);
  assert.equal(await clockButton(block, "back").isDisabled(), true);
  await seek(block, frames - 1);
  assert.equal(await clockButton(block, "step").isDisabled(), true);
}

/** The rules every way of splitting keeps, read off a table: its chunks cover sentences 1 to n in order, none is over the budget unless marked, and boundary + penalty = cost. */
function keepsTheRules(name: string, chunks: TableChunk[], n: number, max: number, total: number): void {
  assert.ok(chunks.length > 0, `${name}: no chunk`);
  assert.equal(chunks[0].start, 0, `${name} starts at sentence 1`);
  for (let k = 1; k < chunks.length; k++) assert.equal(chunks[k].start, chunks[k - 1].end, `${name}: chunk ${k + 1} starts where chunk ${k} ends`);
  assert.equal(chunks[chunks.length - 1].end, n, `${name} ends with sentence ${n}`);
  for (const [k, c] of chunks.entries()) {
    if (c.over) assert.equal(c.end - c.start, 1, `${name}: chunk ${k + 1} is over the budget and is more than one sentence`);
    else assert.ok(c.tokens <= max, `${name}: chunk ${k + 1} has ${c.tokens} tokens, over the budget of ${max}, and is not marked`);
    if (c.boundary !== undefined) assert.equal(c.boundary + (c.penalty ?? 0), c.cost, `${name}: chunk ${k + 1}: ${c.cells.join(" | ")}`);
  }
  if (chunks[chunks.length - 1].boundary !== undefined) assert.equal(chunks[chunks.length - 1].boundary, 0, `${name}: the last chunk ends with the text, at no boundary`);
  assert.equal(
    chunks.reduce((s, c) => s + c.cost, 0),
    total,
    `${name}: the costs add up to the caption's total`,
  );
}

/** Both rows of the strip and both tables say the same: each chunk's tokens and cost, and each row's total. */
async function rowsMatchTables(cuts: Locator): Promise<void> {
  for (const row of ["fill", "best"] as const) {
    const table = await chunksOf(cutTable(cuts, row));
    const g = strip(cuts).locator(`g.row-${row}`);
    const tokens = await g.locator("text.band-tokens").allTextContents();
    const costs = await g.locator("g.costs text.band-cost").allTextContents();
    assert.deepEqual(tokens, table.map((c) => String(c.tokens)), `the ${row} row's bands and its table`);
    assert.deepEqual(costs, table.map((c) => String(c.cost)), `the ${row} row's costs and its table`);
    assert.equal(await g.locator("text.row-total").textContent(), `total ${(await captionTotal(cutTable(cuts, row))).total}`);
    assert.equal(await g.locator("rect.turbo-cut-band").count(), table.length);
  }
}

// ---------------------------------------------------------------------
// Both blocks: Run, the scroll to the answer, reduced motion.

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  for (const which of ["cuts", "solve"] as const) {
    test(`Run on the ${which} block answers and brings the answer into view, never past its first line, with its clock in view (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, { skip: !BUNDLES }, async () => {
      await onLesson(MODELS, { width: 1280, height: 800, reducedMotion }, async (page, blocks) => {
        const block = blocks[which];
        await run(block);
        assert.match((await status(block).textContent()) ?? "", /^Answered in /);
        await scrolled(page);
        const answer = await block.locator(".turbo-answer").boundingBox();
        if (!answer) throw new Error("the answer has no box");
        const high = await page.evaluate(() => window.innerHeight);
        assert.ok(answer.y >= 0, `the answer's top is ${answer.y} px, above the screen`);
        assert.ok(answer.y + answer.height <= high || answer.y <= 40, `the answer runs from ${answer.y} to ${answer.y + answer.height} px in a window ${high} px high`);
        const clock = await block.locator(".turbo-answer .turbo-clock").boundingBox();
        if (!clock) throw new Error("the clock has no box");
        assert.ok(clock.y >= 0 && clock.y + clock.height <= high, `the clock runs from ${clock.y} to ${clock.y + clock.height} px in a window ${high} px high`);
        if (reducedMotion === "reduce") {
          const frames = await frameCount(block);
          assert.equal(await counter(block).textContent(), `Frame ${frames} of ${frames}`, "with reduced motion the figure opens on its last frame");
          assert.equal(await clockButton(block, "play").isVisible(), false);
          assert.equal(await scrubber(block).inputValue(), String(frames - 1));
        }
      });
    });
  }
}

// ---------------------------------------------------------------------
// `run cuts`

test("the cuts block plays 6 frames by itself, and Pause, Step, Back and the scrubber move it, its narration a status that changes every frame", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { cuts }) => {
    await run(cuts);
    assert.equal(await frameCount(cuts), CUTS_FRAMES);
    await clockWorks(cuts, CUTS_FRAMES);
    assert.equal(await narration(cuts).getAttribute("role"), "status");
    varied(await narrations(cuts));
  });
});

test("the cuts strip is one Tab stop whose arrow keys, Home and End walk the sentences, each reading the line under the strip", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cuts }) => {
    await run(cuts);
    const wrap = cuts.locator(".turbo-cut-wrap");
    assert.equal(await tabStops(wrap), 1, "the strip's frame holds one Tab stop");
    await strip(cuts).focus();
    await page.keyboard.press("Tab");
    assert.equal(await wrap.evaluate((w) => w.contains(document.activeElement)), false, "Tab leaves the strip");
    await page.keyboard.press("Shift+Tab");
    assert.equal(await strip(cuts).evaluate((s) => document.activeElement === s), true, "Shift+Tab comes back to it");
    const n = Number(await strip(cuts).getAttribute("aria-valuemax"));
    const read = await sentenceReadings(cuts);
    assert.equal(read.length, n);
    read.forEach((line, i) => assert.equal(sentenceOf(line).i, i + 1, line));
    for (let i = 1; i < n; i++) assert.notEqual(read[i], read[i - 1], `sentences ${i} and ${i + 1} read the same`);
    // Every sentence's tokens add up to the text's, as the note states them.
    const total = read.reduce((s, l) => s + sentenceOf(l).tokens, 0);
    assert.match(await note(cuts), new RegExp(`: ${n} sentences, ${total} tokens, `));
    await page.keyboard.press("End");
    assert.equal(await pointed(cuts).textContent(), read[n - 1]);
    assert.equal(await strip(cuts).getAttribute("aria-valuenow"), String(n));
    await page.keyboard.press("ArrowLeft");
    assert.equal(await pointed(cuts).textContent(), read[n - 2]);
    await page.keyboard.press("Home");
    assert.equal(await pointed(cuts).textContent(), read[0]);
    assert.equal(await strip(cuts).getAttribute("aria-valuenow"), "1");
  });
});

test("the cuts strip's keys go on from the last sentence to the chunks, and every reading is the strip's accessible text", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cuts }) => {
    await run(cuts);
    await strip(cuts).focus();
    await page.keyboard.press("Home");
    assert.equal(await strip(cuts).getAttribute("aria-valuetext"), await pointed(cuts).textContent(), "a screen reader reads what the line under the strip says");
    await page.keyboard.press("End");
    const last = (await pointed(cuts).textContent()) ?? "";
    await page.keyboard.press("ArrowRight");
    const next = (await pointed(cuts).textContent()) ?? "";
    assert.notEqual(next, last, "the right arrow key from the last sentence reaches a chunk");
    assert.match(next, /^(Greedy|Optimal) chunking, chunk 1: /);
    assert.equal(await strip(cuts).getAttribute("aria-valuetext"), next);
  });
});

test("pointing at a sentence, a boundary and a chunk reads what the keys and the tables read for it", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cuts }) => {
    await run(cuts);
    const read = await sentenceReadings(cuts);
    await page.mouse.move(2, 2);
    const box = async (l: Locator) => {
      const b = await l.boundingBox();
      if (!b) throw new Error("a part of the strip has no box");
      return b;
    };
    // A sentence: its block, near its top left corner, clear of its number.
    const sentences = strip(cuts).locator("g.turbo-cut-sentence rect");
    for (const i of [0, 4, 7, read.length - 1]) {
      const b = await box(sentences.nth(i));
      await page.mouse.move(b.x + 3, b.y + 3);
      assert.equal(await pointed(cuts).textContent(), read[i], `pointing at sentence ${i + 1}`);
    }
    // A boundary: the post after sentence i reads sentence i, whose reading says what the boundary costs.
    const posts = strip(cuts).locator("g.turbo-cut-post");
    assert.equal(await posts.count(), read.length - 1);
    const misread: string[] = [];
    for (let i = 0; i < read.length - 1; i++) {
      const b = await box(posts.nth(i).locator("rect.stem"));
      await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2);
      const got = (await pointed(cuts).textContent()) ?? "";
      if (got !== read[i]) misread.push(`the boundary after sentence ${i + 1} reads "${got.slice(0, 40)}"`);
    }
    assert.deepEqual(misread, [], "each boundary reads the sentence before it");
    // A chunk: what it reads is what its row of the table reads when the keys on the table's box walk to that row.
    for (const row of ["fill", "best"] as const) {
      const bands = strip(cuts).locator(`g.row-${row} rect.turbo-cut-band`);
      const rows = cutTable(cuts, row).locator("tbody tr");
      assert.equal(await bands.count(), await rows.count());
      for (let k = 0; k < (await bands.count()); k++) {
        await page.mouse.move(2, 2);
        const b = await box(bands.nth(k));
        await page.mouse.move(b.x + 4, b.y + b.height / 2);
        const byPointer = (await pointed(cuts).textContent()) ?? "";
        assert.ok(byPointer.startsWith(`${ROWS[row]}, chunk ${k + 1}: `), byPointer);
        await page.mouse.move(2, 2);
        await tableBox(cutTable(cuts, row)).focus();
        await page.keyboard.press("Home");
        for (let j = 0; j < k; j++) await page.keyboard.press("ArrowDown");
        assert.equal(await pointed(cuts).textContent(), byPointer, `the ${row} row's chunk ${k + 1}: its band and its table row`);
        assert.match((await rows.nth(k).getAttribute("class")) ?? "", /(^| )lit( |$)/);
        assert.match((await bands.nth(k).getAttribute("class")) ?? "", /(^| )lit( |$)/);
      }
    }
  });
});

test("moving the budget redraws both rows and both tables with no call, and Ask the server makes one call and says whether its chunks are the page's", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (page, { cuts }) => {
    await run(cuts);
    await settled(page);
    const sent = calls(page, METHOD);
    assert.equal(await slider(cuts).inputValue(), String(MAX));
    const atStart = await asked(cuts).textContent();
    assert.match(atStart ?? "", sameAt(MAX));
    assert.equal(await askButton(cuts).isDisabled(), true, "the server's answer at the lesson's budget is on the page");
    let before = [await cutTable(cuts, "fill").innerText(), await cutTable(cuts, "best").innerText()];
    for (const max of [100, 140, 16, 256, 59, 113]) {
      await budget(cuts, max);
      await settled(page);
      assert.equal(sent.count(), 0, `moving the budget to ${max} sent a call`);
      const now = [await cutTable(cuts, "fill").innerText(), await cutTable(cuts, "best").innerText()];
      assert.notEqual(now[0], before[0], `the table of greedy chunking at ${max}`);
      assert.notEqual(now[1], before[1], `the table of optimal chunking at ${max}`);
      before = now;
      for (const row of ["fill", "best"] as const) assert.equal((await captionTotal(cutTable(cuts, row))).budget, max);
      await rowsMatchTables(cuts);
      // The page's own calculation: nothing asked at this budget yet, and the note still names the budget the server was asked at.
      assert.equal(await asked(cuts).textContent(), "");
      assert.equal(await askButton(cuts).textContent(), `Ask the server at ${max}`);
      assert.equal(await askButton(cuts).isEnabled(), true);
      assert.match(await note(cuts), new RegExp(` at a budget of ${MAX}\\.$`));
      assert.match((await narration(cuts).textContent()) ?? "", new RegExp(`^At a budget of ${max}[ ,]`), "the narration says what the budget did");
    }
    // One ask, one call; the answer stays with its budget.
    await budget(cuts, 100);
    const said = await askServer(cuts);
    assert.equal(sent.count(), 1, "Ask the server makes one call");
    assert.match(said, sameAt(100));
    assert.equal(await askButton(cuts).isDisabled(), true);
    await budget(cuts, 101);
    assert.equal(await asked(cuts).textContent(), "");
    await budget(cuts, 100);
    assert.equal(await asked(cuts).textContent(), said, "the answer at 100 comes back with its budget");
    await budget(cuts, MAX);
    assert.equal(await asked(cuts).textContent(), atStart, `and so does the first answer, at ${MAX}`);
    await settled(page);
    assert.equal(sent.count(), 1, "and with no call");
  });
});

test("with reduced motion, moving the budget to one that gives fewer chunks redraws both rows and both tables with no page error", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cuts }, errors) => {
    await run(cuts);
    for (const max of [59, 113, 256]) {
      await budget(cuts, max);
      await page.waitForTimeout(200);
      assert.deepEqual(errors, [], `moving the budget to ${max}`);
      for (const row of ["fill", "best"] as const) assert.equal((await captionTotal(cutTable(cuts, row))).budget, max, `the ${row} table follows the slider to ${max}`);
      await rowsMatchTables(cuts);
    }
  });
});

test("at every budget greedy and optimal chunking cover the sentences in order, keep to the budget unless marked, and add up", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (page, { cuts }) => {
    await run(cuts);
    const n = Number(await strip(cuts).getAttribute("aria-valuemax"));
    for (const max of [MAX, 16, 59, 100, 140, 256]) {
      if (max !== MAX) await budget(cuts, max);
      await settled(page);
      for (const row of ["fill", "best"] as const) {
        const table = cutTable(cuts, row);
        const { budget: at, total } = await captionTotal(table);
        assert.equal(at, max);
        keepsTheRules(`${row} at ${max}`, await chunksOf(table), n, max, total);
      }
      await rowsMatchTables(cuts);
      // Optimal chunking never costs more than greedy chunking.
      const [fill, best] = [await captionTotal(cutTable(cuts, "fill")), await captionTotal(cutTable(cuts, "best"))];
      assert.ok(best.total <= fill.total, `at ${max} optimal chunking costs ${best.total} and greedy chunking ${fill.total}`);
    }
  });
});

test("for a text in two headed sections the cuts block shows only the server's chunks, and still plays, reads and has its table", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (page, { cuts }) => {
    await runText(cuts, SECTIONS);
    assert.equal(await frameCount(cuts), SERVER_FRAMES);
    await clockWorks(cuts, SERVER_FRAMES);
    const said = await narrations(cuts);
    varied(said);
    const table = serverTable(cuts);
    const { total } = await captionTotal(table);
    assert.match(await table.locator("caption").textContent() ?? "", /^The server's chunks at a budget of 64: /);
    const chunks = await chunksOf(table);
    const after = splitsOf(chunks);
    assert.ok(after.length > 0, "two sections are two chunks or more");
    const where = after.length === 1 ? `sentence ${after[0]}` : `sentences ${after.slice(0, -1).join(", ")} and ${after[after.length - 1]}`;
    assert.equal(said[SERVER_FRAMES - 1], `${SECTIONS_ONLY} The text is split after ${where}, for a total cost of ${total}.`);
    const n = Number(await strip(cuts).getAttribute("aria-valuemax"));
    keepsTheRules("the server's chunks", chunks, n, MAX, total);
    for (const row of ["fill", "best"] as const) assert.equal(await cutTable(cuts, row).count(), 0, `no table of ${ROWS[row]}`);
    assert.equal(await slider(cuts).count(), 0, "no budget slider");
    const read = await sentenceReadings(cuts);
    assert.equal(sentenceOf(read[0]).i, 1);
    const band = await strip(cuts).locator("g.row-best rect.turbo-cut-band").first().boundingBox();
    if (!band) throw new Error("the server's first chunk has no box");
    await page.mouse.move(band.x + 4, band.y + band.height / 2);
    assert.match((await pointed(cuts).textContent()) ?? "", /^The server's chunks, chunk 1: sentences? 1/);
  });
});

test("a text of one sentence gives one chunk and has no boundary", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts }) => {
    await runText(cuts, TEXTS[0].slice(0, TEXTS[0].indexOf(".") + 1));
    assert.equal(await frameCount(cuts), CUTS_FRAMES);
    const said = await narrations(cuts);
    assert.equal(said[2], "The text is one sentence, so there is no boundary to split it at.");
    for (const row of ["fill", "best"] as const) {
      const chunks = await chunksOf(cutTable(cuts, row));
      assert.equal(chunks.length, 1, `${row}: one chunk`);
      assert.deepEqual([chunks[0].start, chunks[0].end, chunks[0].boundary], [0, 1, 0]);
    }
    assert.equal(await strip(cuts).locator("path.turbo-cut-mark").count(), 0, "no line where the text is split");
    assert.equal(await strip(cuts).locator("g.turbo-cut-post").count(), 0, "no boundary, no post");
  });
});

test("a text of one paragraph of many sentences plays, and every boundary is one between two sentences", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts }) => {
    await runText(cuts, ONE_LINE);
    assert.equal(await frameCount(cuts), CUTS_FRAMES);
    varied(await narrations(cuts));
    const posts = strip(cuts).locator("g.turbo-cut-post");
    const n = Number(await strip(cuts).getAttribute("aria-valuemax"));
    assert.equal(await posts.count(), n - 1);
    assert.equal(await strip(cuts).locator("g.turbo-cut-post.reason-sentence").count(), n - 1);
    for (const row of ["fill", "best"] as const) {
      const table = cutTable(cuts, row);
      keepsTheRules(row, await chunksOf(table), n, MAX, (await captionTotal(table)).total);
    }
  });
});

// ---------------------------------------------------------------------
// `run solve`

test("the solve block plays n + 3 frames by itself, and Pause, Step, Back and the scrubber move it, its narration a status that changes every frame", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { solve }) => {
    await run(solve);
    const n = (await entries(solve)).length;
    assert.equal(n, 17);
    assert.equal(await frameCount(solve), n + 3);
    await clockWorks(solve, n + 3);
    assert.equal(await narration(solve).getAttribute("role"), "status");
    varied(await narrations(solve));
  });
});

test("the row of entries is one Tab stop whose keys walk it, each entry reading a sum that adds up to the table's numbers", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { solve }) => {
    await run(solve);
    const wrap = solve.locator(".turbo-solve-wrap");
    assert.equal(await tabStops(wrap), 1, "the figure holds one Tab stop");
    await cells(solve).focus();
    await page.keyboard.press("Tab");
    assert.equal(await wrap.evaluate((w) => w.contains(document.activeElement)), false, "Tab leaves the table");
    await page.keyboard.press("Shift+Tab");
    assert.equal(await cells(solve).evaluate((c) => document.activeElement === c), true, "Shift+Tab comes back to it");
    const table = await entries(solve);
    const n = table.length;
    await page.keyboard.press("Home");
    for (let i = 1; i <= n; i++) {
      const line = (await pointed(solve).textContent()) ?? "";
      assert.equal(await cells(solve).getAttribute("aria-valuetext"), line, "a screen reader reads what the line under the table says");
      assert.equal(await cells(solve).getAttribute("aria-valuenow"), String(i));
      const c = cellOf(line);
      assert.equal(c.from, i);
      assert.equal(c.boundary + c.penalty + c.rest, c.total, line);
      const e = table.find((r) => r.from === i);
      assert.deepEqual([c.candidates, c.end, c.boundary, c.penalty, c.rest, c.total], [e?.candidates, e?.end, e?.boundary, e?.penalty, e?.rest, e?.total], `sentence ${i}: the reading and the table`);
      await page.keyboard.press("ArrowRight");
    }
    await page.keyboard.press("End");
    assert.equal(cellOf((await pointed(solve).textContent()) ?? "").from, n);
    await page.keyboard.press("ArrowLeft");
    assert.equal(cellOf((await pointed(solve).textContent()) ?? "").from, n - 1);
  });
});

test("each entry is the lowest total of its candidate chunks, the earliest end on a tie, and its rest is the entry of the sentence after its chunk", { skip: !BUNDLES }, async () => {
  for (const text of [STORY, ["# Around the world", ...TEXTS].join("\n")]) {
    await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { solve }) => {
      await runText(solve, text);
      const table = await entries(solve);
      const n = table.length;
      const totalOf = new Map(table.map((e) => [e.from, e.total]));
      for (const e of table) {
        assert.equal(e.boundary + e.penalty + e.rest, e.total, `sentence ${e.from}: ${e.cells.join(" | ")}`);
        assert.equal(e.rest, e.end === null ? 0 : totalOf.get(e.end + 1), `sentence ${e.from}'s rest`);
        if (e.end === null) assert.equal(e.boundary, 0, `sentence ${e.from}'s chunk runs to the end of the text, where there is no boundary`);
      }
      // The frames that fill each entry, last sentence first: its candidates, and the best of them.
      for (let i = n; i >= 1; i--) {
        await seek(solve, 1 + n - i);
        const shown = await candidates(solve);
        const e = table.find((r) => r.from === i);
        assert.equal(shown.length, e?.candidates, `sentence ${i}: its candidate chunks`);
        const totals = shown.map((t) => Number(/(\d+)$/.exec(t.sum)?.[1]));
        assert.ok(totals.every((t) => Number.isInteger(t)), `sentence ${i}: every candidate is labelled with its sum: ${shown.map((t) => t.sum).join("; ")}`);
        const least = Math.min(...totals);
        const best = shown.findIndex((t) => t.best);
        assert.equal(shown.filter((t) => t.best).length, 1, `sentence ${i}: one best candidate`);
        assert.equal(totals[best], least, `sentence ${i}: the best has the lowest total of ${totals.join(", ")}`);
        assert.equal(best, totals.indexOf(least), `sentence ${i}: on a tie, the earliest end`);
        assert.equal(totals[best], e?.total);
        for (const t of shown.filter((x) => /=/.test(x.sum))) {
          const m = /^(\d+) \+ (\d+) \+ (\d+) = (\d+)$/.exec(t.sum);
          assert.ok(m && Number(m[1]) + Number(m[2]) + Number(m[3]) === Number(m[4]), `sentence ${i}: ${t.sum}`);
        }
      }
    });
  }
});

test("the solve block's last frames read the table from sentence 1 to the end, and give the chunks the cuts block shows as the server's", { skip: !BUNDLES }, async () => {
  for (const text of [STORY, ONE_LINE]) {
    await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts, solve }) => {
      await runText(cuts, text);
      await runText(solve, text);
      const server = await chunksOf(cutTable(cuts, "best"));
      const n = (await entries(solve)).length;
      await seek(solve, n + 1);
      const hops = walked((await narration(solve).textContent()) ?? "");
      assert.deepEqual(
        hops,
        server.map((c) => [c.start + 1, c.end === n ? null : c.end]),
        "the chunks read from the table and the server's",
      );
      assert.equal(hops[0][0], 1, "the first chunk starts at sentence 1");
      assert.equal(hops[hops.length - 1][1], null, "and ends with the text");
      const paths = solve.locator("svg.turbo-solve-svg g.hops path");
      assert.equal(await paths.count(), server.length, "an arc for each chunk");
      assert.match((await paths.last().getAttribute("class")) ?? "", /\blast\b/);
      const { total } = await captionTotal(cutTable(cuts, "best"));
      const after = splitsOf(server);
      const line = (await solve.locator("p.turbo-solve-sum").first().textContent()) ?? "";
      assert.equal(line, `Split after sentences ${after.slice(0, -1).join(", ")} and ${after[after.length - 1]}: total cost ${total}.`);
    });
  }
});

test("for a text in two headed sections the solve block shows only the server's chunks", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { solve }) => {
    await runText(solve, SECTIONS, ".turbo-answer table.turbo-solve-table");
    assert.equal(await solve.locator(".turbo-answer .turbo-says").textContent(), SECTIONS_ONLY);
    assert.equal(await solve.locator(".turbo-answer .turbo-clock").count(), 0, "nothing plays");
    const rows = await solve.locator("table.turbo-solve-table tbody tr").count();
    assert.ok(rows >= 1);
    assert.match((await solve.locator("table.turbo-solve-table caption").textContent()) ?? "", /^The server's chunks at a budget of 64: total cost \d+\.$/);
  });
});

test("where only the server's chunks are shown, they are the same in both blocks", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900 }, async (_page, { cuts, solve }) => {
    await runText(cuts, SECTIONS);
    await runText(solve, SECTIONS, ".turbo-answer table.turbo-solve-table");
    const fromCuts = (await chunksOf(serverTable(cuts))).map((c) => c.cells.slice(1));
    const fromSolve = await solve.locator("table.turbo-solve-table tbody tr").evaluateAll((rows) => rows.map((r) => [...r.querySelectorAll("td")].map((c) => c.textContent ?? "")));
    assert.deepEqual(fromSolve, fromCuts);
    for (const cells of fromSolve) span(cells[0]);
  });
});

// ---------------------------------------------------------------------
// A phone's width.

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px the lesson does not scroll sideways after both blocks have run, every control stays in its block, and the tables are readable (${colorScheme})`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width: 390, height: 844, colorScheme, reducedMotion: "reduce" }, async (page, { cuts, solve }) => {
      await run(cuts);
      await run(solve);
      const wide = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
      assert.ok(wide[0] <= wide[1], `the page is ${wide[0]} px wide in a window of ${wide[1]} px`);
      const out = await page.evaluate(() => {
        const found: string[] = [];
        for (const block of document.querySelectorAll("figure.turbo-block")) {
          const b = block.getBoundingClientRect();
          for (const c of block.querySelectorAll("button, select, textarea, input, .turbo-scroll, .turbo-cut-box, .turbo-solve-box, details")) {
            const r = c.getBoundingClientRect();
            if (!r.width || !r.height) continue;
            if (r.left < b.left - 0.5 || r.right > b.right + 0.5) found.push(`${c.tagName.toLowerCase()}.${c.className} leaves its block by ${Math.round(Math.max(b.left - r.left, r.right - b.right))} px`);
          }
        }
        return found;
      });
      assert.deepEqual(out, []);
      // Each table: in its own box, all of it reachable by scrolling that box, in type no smaller than 12 px.
      for (const table of await page.locator("table.turbo-cut-table, table.turbo-solve-table").all()) {
        const fit = await table.evaluate((t) => {
          const box = t.closest(".turbo-scroll") as HTMLElement | null;
          const cell = t.querySelector("td") as HTMLElement | null;
          return { boxed: !!box, reach: box ? box.scrollWidth >= t.getBoundingClientRect().width - 0.5 : false, size: cell ? parseFloat(getComputedStyle(cell).fontSize) : 0, caption: t.querySelector("caption")?.textContent ?? "" };
        });
        assert.ok(fit.boxed && fit.reach, `the table "${fit.caption}" is not all inside its scroll box`);
        assert.ok(fit.size >= 12, `the table "${fit.caption}" is set in ${fit.size} px type`);
      }
      // Both figures draw inside their boxes too.
      for (const box of [cuts.locator(".turbo-cut-box"), solve.locator(".turbo-solve-box")]) {
        const b = await box.boundingBox();
        assert.ok(b && b.width <= 390, `a figure's box is ${b?.width} px wide`);
      }
      if (SHOTS) {
        await cuts.screenshot({ path: `${SHOTS}/learn-cuts-cuts-phone-${colorScheme}.png` });
        await solve.screenshot({ path: `${SHOTS}/learn-cuts-solve-phone-${colorScheme}.png` });
      }
    });
  });
}

// ---------------------------------------------------------------------
// The budget's box, the tables' keys, the strip's keys, a finger, the
// candidates' readings, room for every entry, and one colour a meaning.

/** The contrast of a CSS colour against another, as WCAG 2 counts it. */
function contrast(a: string, b: string): number {
  const rgb = (c: string): number[] => {
    if (c.startsWith("#")) return [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
    return (c.match(/[\d.]+/g) ?? []).slice(0, 3).map(Number);
  };
  const lum = (c: string): number => {
    const [r, g, bl] = rgb(c).map((v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * bl;
  };
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

test("the budget row is its name, a slider as wide as the row allows, a box for the number and the button; the box and the slider follow each other", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts }) => {
    await run(cuts);
    const order = await cuts.locator(".turbo-cut-dials > *").evaluateAll((es) => es.map((e) => (e.matches("input[type=range]") ? "slider" : e.matches("input[type=number]") ? "number" : e.tagName.toLowerCase())));
    assert.deepEqual(order, ["span", "slider", "number", "button"]);
    assert.equal(await cuts.locator(".turbo-cut-dials > span").textContent(), "Budget");
    assert.equal(await numberBox(cuts).getAttribute("aria-label"), "Budget, in tokens");
    for (const a of ["min", "max", "step"]) assert.equal(await numberBox(cuts).getAttribute(a), await slider(cuts).getAttribute(a), a);
    const [row, track] = [await cuts.locator(".turbo-cut-dials").boundingBox(), await slider(cuts).boundingBox()];
    assert.ok(row && track && track.width >= row.width * 0.45, `the slider is ${track?.width} px of a row ${row?.width} px wide`);
    // A single token by its number: the slider, both tables and the button follow.
    await numberBox(cuts).fill("113");
    assert.equal(await slider(cuts).inputValue(), "113");
    for (const r of ["fill", "best"] as const) assert.equal((await captionTotal(cutTable(cuts, r))).budget, 113);
    assert.equal(await askButton(cuts).textContent(), "Ask the server at 113");
    await rowsMatchTables(cuts);
    // The slider moves the box.
    await budget(cuts, 59);
    // A number out of range moves nothing, and the box goes back to the budget shown when it is left.
    await numberBox(cuts).fill("9");
    assert.equal(await slider(cuts).inputValue(), "59");
    await numberBox(cuts).dispatchEvent("change");
    assert.equal(await numberBox(cuts).inputValue(), "59");
  });
});

test("each table under the strip is one Tab stop whose arrow keys walk its rows, and its last row sums its columns", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cuts }) => {
    await run(cuts);
    for (const row of ["fill", "best"] as const) {
      const table = cutTable(cuts, row);
      const box = tableBox(table);
      assert.equal(await tabStops(box), 1, `the ${row} table is one Tab stop`);
      const chunks = await chunksOf(table);
      const sum = (f: (c: TableChunk) => number): string => String(chunks.reduce((s, c) => s + f(c), 0));
      assert.deepEqual(await footOf(table), ["total", sum((c) => c.tokens), sum((c) => c.boundary ?? 0), sum((c) => c.penalty ?? 0), sum((c) => c.cost)]);
      assert.equal((await footOf(table))[4], String((await captionTotal(table)).total));
      const name = ROWS[row];
      await box.focus();
      await page.keyboard.press("ArrowDown");
      assert.match((await pointed(cuts).textContent()) ?? "", new RegExp(`^${name}, chunk 1: `));
      assert.match((await table.locator("tbody tr").first().getAttribute("class")) ?? "", /(^| )lit( |$)/);
      assert.match((await strip(cuts).locator(`g.row-${row} rect.turbo-cut-band`).first().getAttribute("class")) ?? "", /(^| )lit( |$)/);
      await page.keyboard.press("End");
      await page.keyboard.press("ArrowDown");
      assert.match((await pointed(cuts).textContent()) ?? "", new RegExp(`^${name}, chunk ${chunks.length}: `));
      await page.keyboard.press("Escape");
      assert.match((await pointed(cuts).textContent()) ?? "", /^Point at /, "Escape lets go");
    }
  });
});

test("the strip's Up and Down keys move as Right and Left do without scrolling the page, its value is set before any key, and a chunk the pointer leaves gives the reading back to the cursor", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { cuts }) => {
    await run(cuts);
    await scrolled(page);
    await strip(cuts).focus();
    assert.equal(await strip(cuts).getAttribute("aria-valuenow"), "1");
    const top = await page.evaluate(() => scrollY);
    const at = async (): Promise<number> => sentenceOf((await pointed(cuts).textContent()) ?? "").i;
    await page.keyboard.press("ArrowUp");
    assert.equal(await at(), 1);
    await page.keyboard.press("ArrowUp");
    assert.equal(await at(), 2);
    await page.keyboard.press("ArrowDown");
    assert.equal(await at(), 1);
    assert.equal(await page.evaluate(() => scrollY), top, "Up and Down do not scroll the page");
    const line = (await pointed(cuts).textContent()) ?? "";
    const band = await strip(cuts).locator("g.row-best rect.turbo-cut-band").first().boundingBox();
    if (!band) throw new Error("the first chunk has no box");
    await page.mouse.move(band.x + 4, band.y + band.height / 2);
    assert.match((await pointed(cuts).textContent()) ?? "", /^Optimal chunking, chunk 1: /);
    await page.mouse.move(band.x + 4, band.y - 30);
    assert.equal(await pointed(cuts).textContent(), line, "the chunk left, the line reads the cursor again");
    assert.equal(await strip(cuts).getAttribute("aria-valuetext"), line);
  });
});

test("on a phone a tap on a sentence, a chunk, an entry, a candidate or a table's row reads it, and the reading stays when the finger lifts", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 390, height: 844, touch: true, reducedMotion: "reduce" }, async (page, { cuts, solve }) => {
    const tapped = async (block: Locator, part: Locator): Promise<string> => {
      await part.scrollIntoViewIfNeeded();
      const b = await part.boundingBox();
      if (!b) throw new Error("a part of the figure has no box");
      await page.touchscreen.tap(b.x + b.width / 2, b.y + b.height / 2);
      const line = (await pointed(block).textContent()) ?? "";
      await page.waitForTimeout(400);
      assert.equal(await pointed(block).textContent(), line, "the reading stays");
      return line;
    };
    await run(cuts);
    const read = await sentenceReadings(cuts);
    for (const i of [0, 8, read.length - 1]) assert.equal(await tapped(cuts, strip(cuts).locator("g.turbo-cut-sentence rect").nth(i)), read[i]);
    for (const row of ["fill", "best"] as const) {
      const band = await tapped(cuts, strip(cuts).locator(`g.row-${row} rect.turbo-cut-band`).nth(1));
      assert.ok(band.startsWith(`${ROWS[row]}, chunk 2: `), band);
      assert.ok((await tapped(cuts, cutTable(cuts, row).locator("tbody tr").nth(2))).startsWith(`${ROWS[row]}, chunk 3: `));
    }
    await run(solve);
    const n = (await entries(solve)).length;
    // The frame that fills the entry for sentence 9: the entries from 9 on are filled, and its candidates are drawn.
    await seek(solve, 1 + n - 9);
    assert.equal(cellOf(await tapped(solve, solve.locator("svg.turbo-solve-svg g.cells g.cell").nth(8))).from, 9);
    assert.match(await tapped(solve, solve.locator("svg.turbo-solve-svg g.tries g.try rect.bracket").nth(1)), /^Sentences 9 to 10 as a chunk: /);
    // The keys go on from what was pressed.
    await page.keyboard.press("ArrowRight");
    assert.match((await pointed(solve).textContent()) ?? "", /^Sentences 9 to 11 as a chunk: /);
    assert.equal(cellOf(await tapped(solve, solve.locator("table.turbo-solve-table tbody tr").first())).from, n);
  });
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`pointing at a candidate chunk reads its own sum, the keys reach the candidates after the entries, and every sum has a contrast of 4.5 or more (${colorScheme})`, { skip: !BUNDLES }, async () => {
    await onLesson(MODELS, { width: 1280, height: 900, colorScheme, reducedMotion: "reduce" }, async (page, { solve }) => {
      await run(solve);
      const n = (await entries(solve)).length;
      // The frame that fills the entry for sentence 9.
      await seek(solve, 1 + n - 9);
      const shown = await candidates(solve);
      const groups = solve.locator("svg.turbo-solve-svg g.tries g.try");
      assert.equal(await groups.count(), shown.length);
      const sum = /^(?:Sentence 9|Sentences 9 to \d+) as a chunk(?:, over the budget at \d+ tokens)?(?:, to the end of the text)?: (\d+) for the boundary \+ (\d+) for the size \+ (\d+) for the rest = (\d+)\.( This is the lowest total from sentence 9\.)?$/;
      for (let k = 0; k < shown.length; k++) {
        const b = await groups.nth(k).locator("rect.bracket").boundingBox();
        if (!b) throw new Error(`candidate ${k + 1} has no bar`);
        await page.mouse.move(b.x + Math.min(8, b.width / 2), b.y + b.height / 2);
        const line = (await pointed(solve).textContent()) ?? "";
        const m = sum.exec(line);
        if (!m) throw new Error(`candidate ${k + 1} reads: ${line}`);
        assert.equal(Number(m[1]) + Number(m[2]) + Number(m[3]), Number(m[4]), line);
        assert.ok(shown[k].sum.endsWith(m[4]), `candidate ${k + 1}: the picture's ${shown[k].sum} and the reading's ${m[4]}`);
        assert.equal(!!m[5], shown[k].best, `candidate ${k + 1}: the best or not`);
      }
      await page.mouse.move(2, 2);
      await cells(solve).focus();
      await page.keyboard.press("End");
      await page.keyboard.press("ArrowRight");
      const first = (await pointed(solve).textContent()) ?? "";
      assert.match(first, /^Sentence 9 as a chunk: /, "the right arrow key from the last entry reaches the first candidate");
      assert.equal(await cells(solve).getAttribute("aria-valuetext"), first);
      // Every sum's text, the best one's and the others', against the page.
      const ratios = await solve.locator("svg.turbo-solve-svg g.try text.sum").evaluateAll((ts) => {
        const page = getComputedStyle(document.documentElement).getPropertyValue("--page").trim();
        return ts.map((t) => {
          const st = getComputedStyle(t);
          return { fill: st.fill, opacity: Number(st.fillOpacity) * Number(st.opacity), page, text: t.textContent ?? "" };
        });
      });
      assert.ok(ratios.length > 0);
      for (const r of ratios) {
        assert.equal(r.opacity, 1, `the sum ${r.text} is drawn at full strength`);
        const c = contrast(r.fill, r.page);
        assert.ok(c >= 4.5, `the sum ${r.text} is ${c.toFixed(2)}:1 against the page`);
      }
    });
  });
}

test("every entry of the second figure shows its number: the heading exercise, a phone's width and 51 sentences, and the frame's entry comes into view", { skip: !BUNDLES }, async () => {
  const cases: [string, string, number][] = [
    ["the heading exercise", ["# Around the world", ...TEXTS].join("\n"), 1280],
    ["the story at 390", STORY, 390],
    ["three copies of the story", [STORY, STORY, STORY].join("\n"), 1280],
  ];
  for (const [what, text, width] of cases) {
    await onLesson(MODELS, { width, height: 900, reducedMotion: "reduce" }, async (_page, { solve }) => {
      await runText(solve, text);
      const n = (await entries(solve)).length;
      const frames = await frameCount(solve);
      await seek(solve, frames - 1);
      const empty = await solve.locator("svg.turbo-solve-svg g.cells g.cell").evaluateAll((gs) => gs.flatMap((g, i) => ((g.querySelector("text.value")?.textContent ?? "") === "" ? [i + 1] : [])));
      assert.deepEqual(empty, [], `${what}: entries with no number`);
      assert.equal(await solve.locator("svg.turbo-solve-svg g.cells g.cell").count(), n);
      // The frame that fills the entry for sentence 1 shows it, inside the box.
      await seek(solve, n);
      const box = await solve.locator(".turbo-solve-box").boundingBox();
      const cell = await solve.locator("svg.turbo-solve-svg g.cells g.cell").first().locator("rect").boundingBox();
      assert.ok(box && cell && cell.x >= box.x - 0.5 && cell.x + cell.width <= box.x + box.width + 0.5, `${what}: the entry for sentence 1 runs from ${cell?.x} to ${(cell?.x ?? 0) + (cell?.width ?? 0)} in a box from ${box?.x} to ${(box?.x ?? 0) + (box?.width ?? 0)}`);
      assert.ok(((await solve.locator("svg.turbo-solve-svg g.cells g.cell").first().locator("text.value").textContent()) ?? "") !== "", `${what}: the entry for sentence 1 shows its number`);
      if (what === "the heading exercise") {
        // The boundary after the heading: its cost above its post in the figure's own type, and its kind in the key.
        const tower = solve.locator("svg.turbo-solve-svg g.turbo-cut-post.towers text.tower-price");
        assert.equal(await tower.count(), 1);
        const style = await tower.evaluate((t) => [getComputedStyle(t).fontSize, getComputedStyle(t).fontWeight]);
        assert.deepEqual(style, ["11px", "600"]);
        assert.match((await solve.locator(".turbo-stage .turbo-cut-legend").textContent()) ?? "", /another kind of boundary/);
      }
    });
  }
});

test("one meaning, one colour: the lines where the text is split and the chunks of optimal chunking look alike in both figures", { skip: !BUNDLES }, async () => {
  await onLesson(MODELS, { width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { cuts, solve }) => {
    await run(cuts);
    await run(solve);
    const n = (await entries(solve)).length;
    await seek(solve, n + 1);
    const style = (l: Locator, prop: "stroke" | "fill"): Promise<string> => l.evaluate((e, p) => getComputedStyle(e)[p], prop);
    assert.equal(await style(solve.locator("path.turbo-cut-mark.solve-cut").first(), "stroke"), await style(strip(cuts).locator("path.turbo-cut-mark.best").first(), "stroke"), "where the text is split");
    const chosen = solve.locator("svg.turbo-solve-svg g.final rect.turbo-cut-band");
    const best = strip(cuts).locator("g.row-best rect.turbo-cut-band");
    assert.equal(await style(chosen.nth(0), "fill"), await style(best.nth(0), "fill"), "the first chunk");
    assert.equal(await style(chosen.nth(1), "fill"), await style(best.nth(1), "fill"), "the second chunk, the other tint");
    assert.match((await solve.locator(".turbo-solve-legend").last().textContent()) ?? "", /a chosen chunk/);
  });
});
