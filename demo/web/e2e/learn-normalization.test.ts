// The lesson "Normalization in depth" in a real browser against the
// runner's own server (scripts/e2e-web.sh): the page, and the mechanics
// of its first block, `run normalize`. The normalization steps need no
// model, so the runner's small stack answers as a reader's server would,
// and nothing here is skipped. learn-normalization-pairs.test.ts holds
// the second block, learn-normalization-moves.test.ts the moves of both
// and texts of the reader's own, and learn-normalization-numbers.test.ts
// the numbers the lesson states.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import {
  boxes,
  calls,
  clockButton,
  counter,
  failedWith,
  firstScreen,
  frameCount,
  htmlTable,
  lessonText,
  message,
  narration,
  narrations,
  oneTableStop,
  open,
  openLesson,
  outsideBlocks,
  press,
  resets,
  run,
  scrubber,
  seek,
  shownCall,
  status,
  tabStops,
  ticked,
  walkTable,
  widths,
  type Find,
  type Opened,
} from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const PATH = "/learn/text/normalization";
const LESSON = lessonText(PATH);
const METHOD = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";

/** What a line of the lesson stands for once its `\u{AD}` escapes are read. */
const read = (line: string): string => line.replace(/\\u\{([0-9A-F]+)\}/gi, (_, hex) => String.fromCodePoint(parseInt(hex, 16)));
const LINES = LESSON.runs[0].lines.get("text") ?? [];
const TEXT = LINES.map(read).join("\n");
const QUERIES = LESSON.runs[0].lines.get("query") ?? [];
const STEPS = LESSON.runs[0].lines.get("step") ?? [];
/** The names of the views: the text as sent, then the last part of each step's id. */
const VIEWS = ["as sent", ...STEPS.map((s) => s.split(":").pop() ?? s)];
/** The lesson's table of the steps, its first row the text as sent: step, what it does, edits, bytes after it, queries found. */
const TABLE = LESSON.table("Four steps fix it", 0);
const EDITS = TABLE.map((r) => Number(r[2] || 0));
const BYTES = TABLE.map((r) => Number(r[3]));
const FOUND = TABLE.map((r) => Number(r[4]));
/** The frames: the text as a screen shows it, the same with its labels, one for each step, and the way back. */
const FRAMES = 2 + STEPS.length + 1;
const IDLE = "Point at a marked place or at a query to see which bytes it is.";
const enc = new TextEncoder();

interface Blocks {
  telegram: Locator;
  pairs: Locator;
}

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onLesson(o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find: Find = await openLesson(page, BASE, PATH, 2);
    await body(page, { telegram: find("normalize"), pairs: find("pairs") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
const STILL: Opened = { width: 1280, height: 900, reducedMotion: "reduce" };

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
/** The reading line under the clock; its hidden copies, which keep its room, are `p.vt-room` beside it. */
const reads = (block: Locator): Locator => block.locator(".vt-reads-box > p.vt-reads");
const line = async (block: Locator): Promise<string> => (await reads(block).textContent()) ?? "";
const sheet = (block: Locator): Locator => block.locator("section.nz-sheet");
const rows = (block: Locator): Locator => block.locator("ul.nz-queries > li.nz-q");
const stops = (block: Locator): Locator => block.locator(".nz-rail > button[role=tab]");
const queriesBox = (block: Locator): Locator => block.locator('div.turbo-scroll[aria-label="The queries, one per row"]');
const editsBox = (block: Locator): Locator => block.locator('div.turbo-scroll[aria-label="The edits, one per row"]');
/** The rows the arrow keys walk: those of the table's body, the footer left out. */
const bodyRows = (box: Locator): Locator => box.locator("tbody tr");
const queriesChoice = (block: Locator): Locator => block.locator("select");

/** What one frame of the picture shows. */
interface Shown {
  /** The characters in reading order, a label as `<SHY>` and an accent as `<◌́>`. */
  text: string;
  /** The queries and the edits that have a mark, by index, in the order of the marks. */
  hits: number[];
  edits: number[];
  /** The queries whose row is checked, and those whose row says they were lost. */
  on: number[];
  lost: number[];
  /** What stands beside each query, and the count over them. */
  since: string[];
  count: string;
  /** The text a screen reader gets. */
  spoken: string;
  /** The stop of the rail that is selected. */
  stop: string;
}

function shows(block: Locator): Promise<Shown> {
  return block.locator(".nz-stage").evaluate((s) => {
    const marks = (cls: string, kind: string): number[] => [...new Set([...s.querySelectorAll<HTMLElement>(`.nz-band.${cls}:not(.nz-other)`)].map((b) => b.dataset.m ?? "").filter((m) => m.startsWith(kind)).map((m) => Number(m.slice(1))))];
    const which = (cls: string): number[] => [...s.querySelectorAll(".nz-q")].flatMap((q, i) => (q.classList.contains(cls) ? [i] : []));
    return {
      text: [...s.querySelectorAll(".nz-c > .nz-face:not(.out)")].map((f) => (f.matches(".label, .accent") ? `<${f.textContent}>` : (f.textContent ?? ""))).join(""),
      hits: marks("nz-hit", "q"),
      edits: marks("nz-edit", "e"),
      on: which("on"),
      lost: which("lost"),
      since: [...s.querySelectorAll(".nz-since")].map((x) => x.textContent ?? ""),
      count: s.querySelector(".nz-count")?.textContent ?? "",
      spoken: s.querySelector(".nz-spoken")?.textContent ?? "",
      stop: s.querySelector('.nz-rail [aria-selected="true"] .nz-name')?.textContent ?? "",
    };
  });
}

/** Changes a block's boxes: the text, the queries and the steps, those that are given. */
async function fill(block: Locator, to: { text?: string; queries?: string[]; steps?: string[] }): Promise<void> {
  if (to.text !== undefined) await boxes(block).nth(0).fill(to.text);
  if (to.queries) await boxes(block).nth(1).fill(to.queries.join("\n"));
  if (to.steps) await boxes(block).nth(2).fill(to.steps.join("\n"));
}

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the lesson opens with its two run blocks on, nothing missing, each over the lesson's caption, and no error (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, { telegram, pairs }) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Normalization in depth");
        assert.deepEqual(await page.locator("article.lesson h2").allTextContents(), LESSON.headings);
        assert.deepEqual(LESSON.runs.map((r) => r.name), ["normalize", "pairs"]);
        assert.ok(!/^needs:/m.test(LESSON.text), "the lesson names no needs");
        LESSON.says("This lesson needs no model.");
        assert.equal(await page.locator(".need-why, ul.lesson-missing, .unmet").count(), 0);
        for (const [k, block] of [telegram, pairs].entries()) {
          assert.equal(await block.getAttribute("data-turbo-live"), "on");
          assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
          assert.equal(await block.locator(".turbo-answer").evaluate((a) => a.childElementCount), 0, "nothing is drawn before Run");
          const caption = block.locator(":scope > figcaption");
          assert.equal(((await caption.textContent()) ?? "").trim(), LESSON.captions[k]);
          assert.equal(await caption.isVisible(), true);
          const img = block.locator(".turbo-fallback img");
          assert.equal(await img.getAttribute("src"), `/learn/${LESSON.runs[k].lines.get("image")?.[0]}`);
          assert.equal(await img.getAttribute("alt"), LESSON.captions[k]);
          assert.equal(await img.isVisible(), false, "a block that runs shows its boxes, not its picture");
        }
        const [wide, window] = await widths(page);
        assert.ok(wide <= window, `the page is ${wide} px wide in a window of ${window} px`);
      });
    });
  }
}

test("with no script each block shows its picture, loaded, over the lesson's caption", async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ javaScriptEnabled: false, viewport: { width: 1280, height: 900 } });
    const page = await context.newPage();
    await page.goto(`${BASE}${PATH}`);
    const blocks = page.locator("figure.turbo-block");
    assert.equal(await blocks.count(), 2);
    for (let k = 0; k < 2; k++) {
      const img = blocks.nth(k).locator(".turbo-fallback img");
      await page.waitForFunction((e) => (e as HTMLImageElement).complete, await img.elementHandle());
      assert.ok(await img.evaluate((e) => (e as HTMLImageElement).naturalWidth > 0), `block ${k + 1}'s picture did not load: ${await img.getAttribute("src")}`);
      assert.equal(await img.isVisible(), true);
      assert.equal(((await blocks.nth(k).locator(":scope > figcaption").textContent()) ?? "").trim(), LESSON.captions[k]);
    }
  } finally {
    await browser.close();
  }
});

for (const [width, height] of [[1280, 800], [390, 844]] as const) {
  test(`the first Run button is on the first screen at ${width} by ${height}`, async () => {
    await onLesson({ width, height }, async (page, { telegram }) => {
      const at = await firstScreen(page, telegram);
      assert.equal(at.scrollY, 0);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
    });
  });
}

test("the block's boxes hold the lesson's text with its escapes, its queries and its steps, and the queries are normalized too", async () => {
  await onLesson(STILL, async (_page, { telegram }) => {
    assert.equal(LINES.length, 3);
    assert.equal(QUERIES.length, 6);
    assert.equal(STEPS.length, 4);
    assert.equal(await boxes(telegram).count(), 3);
    assert.equal(await boxes(telegram).nth(0).inputValue(), LINES.join("\n"));
    assert.equal(await boxes(telegram).nth(1).inputValue(), QUERIES.join("\n"));
    assert.equal(await boxes(telegram).nth(2).inputValue(), STEPS.join("\n"));
    assert.deepEqual(await queriesChoice(telegram).locator("option").allTextContents(), ["Normalize them too", "Leave them as typed"]);
    assert.equal(await queriesChoice(telegram).inputValue(), "yes");
    LESSON.says("Now set **Queries** to **Leave them as typed** and click **Run**.");
  });
});

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  test(`Run answers with the bytes, the views, the edits and the queries found, and ${FRAMES} frames (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, async () => {
    await onLesson({ width: 1280, height: 800, reducedMotion }, async (_page, { telegram }) => {
      await run(telegram);
      assert.match((await status(telegram).textContent()) ?? "", /^7 calls took \d+(\.\d+)? m?s, measured in this browser\.$/);
      const edits = EDITS.reduce((a, b) => a + b, 0);
      assert.equal(await note(telegram), `The server answered: ${BYTES[0]} bytes sent, ${STEPS.length} views made with ${edits} edits. All ${QUERIES.length} queries are found in the last view.`);
      assert.equal(await frameCount(telegram), FRAMES);
      if (reducedMotion === "reduce") {
        assert.equal(await counter(telegram).textContent(), `Frame ${FRAMES} of ${FRAMES}`, "it opens on its last frame");
        assert.equal(await clockButton(telegram, "play").isVisible(), false);
        assert.equal(await scrubber(telegram).inputValue(), String(FRAMES - 1));
      } else {
        assert.equal(await clockButton(telegram, "play").textContent(), "Pause", "it plays after Run");
        assert.equal(await counter(telegram).textContent(), `Frame 1 of ${FRAMES}`);
      }
    });
  });
}

test("the picture plays by itself to its last frame; Pause, Step, Back and the scrubber move it; its narration is one status that changes every frame", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { telegram }) => {
    await run(telegram);
    const play = clockButton(telegram, "play");
    assert.equal(await ticked(telegram, `Frame 1 of ${FRAMES}`, 20000), `Frame 2 of ${FRAMES}`);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    const paused = (await counter(telegram).textContent()) ?? "";
    await page.waitForTimeout(4500);
    assert.equal(await counter(telegram).textContent(), paused, "paused, the clock stays");
    await seek(telegram, 2);
    await clockButton(telegram, "step").click();
    assert.equal(await counter(telegram).textContent(), `Frame 4 of ${FRAMES}`);
    await clockButton(telegram, "back").click();
    assert.equal(await counter(telegram).textContent(), `Frame 3 of ${FRAMES}`);
    const said = await narrations(telegram);
    assert.equal(said.length, FRAMES);
    for (let n = 0; n < said.length; n++) assert.ok(said[n] !== "" && said[n] !== said[n - 1], `frame ${n + 1} says something of its own`);
    assert.equal(await telegram.locator("p.turbo-says[role=status]").count(), 1);
    assert.equal(await narration(telegram).count(), 1);
    await seek(telegram, 0);
    assert.equal(await clockButton(telegram, "back").isDisabled(), true);
    // Two frames from the end, it plays to the end and stops there.
    await seek(telegram, FRAMES - 2);
    await play.click();
    assert.equal(await ticked(telegram, `Frame ${FRAMES - 1} of ${FRAMES}`, 20000), `Frame ${FRAMES} of ${FRAMES}`);
    assert.equal(await clockButton(telegram, "step").isDisabled(), true);
  });
});

test("each frame draws its view, marks what the view's step edited and the queries it has, and says which of them are found: as the lesson's table counts them", async () => {
  await onLesson(STILL, async (_page, { telegram }) => {
    await run(telegram);
    const said = await narrations(telegram);
    assert.deepEqual(TABLE.map((r) => r[0].replaceAll("`", "")), ["", ...STEPS], "the lesson's table has the block's steps");
    const editTable = await htmlTable(editsBox(telegram).locator("table"));
    /** The edits of a view's step, by their rows in the table of the edits. */
    const editsOf = (view: number): number[] => editTable.flatMap((r, i) => (r[0] === VIEWS[view] ? [i] : []));

    // The text as a screen shows it: nothing is marked, and the hidden characters are not there.
    await seek(telegram, 0);
    let now = await shows(telegram);
    assert.deepEqual([now.hits, now.edits, now.on, now.lost], [[], [], [], []]);
    assert.equal(now.count, "0 of 6");
    assert.equal(now.stop, "as sent");
    assert.ok(now.text.startsWith("Suez a\u0300 Londres. Rowan, directeur police, administration centrale, Scotland place."), now.text);
    assert.ok(!/[<\u00AD\u200B\u00A0]/.test(now.text), "no label, and no hidden character");
    assert.equal(now.spoken, TEXT, "a screen reader gets the text as it was sent");
    assert.equal(said[0], "This is the text you sent, as a screen shows it. None of the 6 queries is found in it.");

    // The same bytes with their labels: a dotted frame on everything a step will change but the capital letters.
    await seek(telegram, 1);
    now = await shows(telegram);
    assert.deepEqual([now.hits, now.on], [[], []]);
    assert.match(now.text, /adminis<SHY>tration/);
    assert.match(now.text, /a<◌\u0300>.+a<◌\u0300>.+e<◌\u0301>tective/);
    assert.match(now.text, /Phileas<NBSP>Fogg/);
    assert.match(now.text, /mandat·<ZWSP><LF>d'arrestation/);
    assert.equal(said[1], `These are the same ${BYTES[0]} bytes, with labels for the hidden characters. The dotted boxes mark what the steps will change, apart from capital letters.`);
    assert.deepEqual(now.edits.sort((a, b) => a - b), [...editsOf(1), ...editsOf(2), ...editsOf(3)], "every edit of the first three steps");

    // One frame for each step.
    for (let view = 1; view < VIEWS.length; view++) {
      await seek(telegram, view + 1);
      now = await shows(telegram);
      const own = editsOf(view);
      assert.equal(own.length, EDITS[view], `${VIEWS[view]}: as many edits as the lesson's table says`);
      assert.deepEqual(now.edits, own, `${VIEWS[view]}: every edit of the step has a mark, and no other`);
      assert.equal(now.on.length, FOUND[view], `${VIEWS[view]}: as many queries as the lesson's table says`);
      assert.deepEqual([...now.hits].sort((a, b) => a - b), now.on, `${VIEWS[view]}: the queries that are checked are the ones marked`);
      assert.equal(now.count, `${FOUND[view]} of 6`);
      assert.deepEqual(now.lost, []);
      assert.equal(now.stop, VIEWS[view]);
      assert.equal(enc.encode(now.spoken).length, BYTES[view], `${VIEWS[view]}: the view's length in bytes`);
      assert.ok(said[view + 1].startsWith(`The step ${VIEWS[view]} made ${EDITS[view]} edits. Now "`), said[view + 1]);
      assert.ok(said[view + 1].endsWith(` found. That makes ${FOUND[view]} of 6.`), said[view + 1]);
    }

    // And back to the text as sent, with all six in their places there.
    await seek(telegram, FRAMES - 1);
    now = await shows(telegram);
    assert.equal(now.stop, "mapped back");
    assert.equal(now.spoken, TEXT);
    assert.deepEqual(now.on, [0, 1, 2, 3, 4, 5]);
    assert.deepEqual([...now.hits].sort(), [0, 1, 2, 3, 4, 5]);
    for (const s of now.since) assert.match(s, /^bytes \d+\.\.\d+$/);
    assert.equal(said[FRAMES - 1], "This is the text as you sent it, with all 6 queries mapped back to their places in it.");
  });
});

test("the characters of every frame stand in reading order, none over another and none outside the sheet, wide and on a phone", async () => {
  for (const [width, height] of [[1280, 900], [390, 844]]) {
    await onLesson({ width, height, reducedMotion: "reduce" }, async (_page, { telegram }) => {
      await run(telegram);
      for (let n = 0; n < FRAMES; n++) {
        await seek(telegram, n);
        const got = await telegram.locator(".nz-text").evaluate((t) => {
          const room = t.getBoundingClientRect();
          const drawn = [...t.querySelectorAll(".nz-c")].filter((c) => c.querySelector(".nz-face"));
          const [cells, texts] = [drawn.map((c) => c.getBoundingClientRect()), drawn.map((c) => c.textContent ?? "")];
          const bad: string[] = [];
          cells.forEach((c, i) => {
            const before = cells[i - 1];
            // One space may hang over the end of its line, as in any text.
            if (c.left < room.left - 0.6 || c.right > room.right + (/^[ \u00b7]$/.test(texts[i]) ? 12 : 0.6)) bad.push(`cell ${i} leaves the sheet: ${c.left} to ${c.right}`);
            if (before && c.top < before.top - 0.6) bad.push(`cell ${i} is above the one before it`);
            if (before && Math.abs(c.top - before.top) < 0.6 && c.left < before.right - 0.6) bad.push(`cell ${i} covers the one before it`);
          });
          return { bad, cells: cells.length, below: Math.max(...cells.map((c) => c.top)) + 20 <= room.bottom };
        });
        assert.deepEqual(got.bad, [], `${width} px, frame ${n + 1}`);
        assert.ok(got.cells > 190 && got.below, `${width} px, frame ${n + 1}: ${got.cells} characters, all inside the sheet's height`);
      }
    });
  }
});

test("from frame to frame nothing in the picture moves up or down but the text's own characters, wide and on a phone", async () => {
  for (const width of [1280, 390]) {
    await onLesson({ width, height: 900, reducedMotion: "reduce" }, async (_page, { telegram }) => {
      await run(telegram);
      const tops: number[][] = [];
      for (let k = 0; k < (await frameCount(telegram)); k++) {
        await seek(telegram, k);
        tops.push(await telegram.locator(".turbo-stage").first().evaluate((s) => [...s.querySelectorAll(".nz-sheet, .nz-q, .turbo-clock")].map((e) => Math.round(e.getBoundingClientRect().top - s.getBoundingClientRect().top))));
      }
      for (const [k, t] of tops.entries()) assert.deepEqual(t, tops[0], `${width} px, frame ${k + 1}: the rows and the clock are where frame 1 has them`);
    });
  }
});

test("the rail has a stop for each view with its bytes and the way back over it: a click shows a view, and the arrow keys go along it as one Tab stop", async () => {
  await onLesson(STILL, async (page, { telegram }) => {
    await run(telegram);
    const names = await stops(telegram).locator(".nz-name").allTextContents();
    assert.deepEqual(names, [...VIEWS, "mapped back"]);
    assert.deepEqual(await stops(telegram).locator(".nz-size").allTextContents(), BYTES.map((b) => `${b} bytes`));
    assert.equal(await telegram.locator(".nz-rail").getAttribute("role"), "tablist");
    // Every stop controls the sheet, and the sheet is named by the stop that is shown.
    const id = await sheet(telegram).getAttribute("id");
    for (let k = 0; k < names.length; k++) assert.equal(await stops(telegram).nth(k).getAttribute("aria-controls"), id);
    // The text as sent opens with its labels, frame 2; each other view has its own frame.
    for (const [k, frame] of [[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]) {
      await stops(telegram).nth(k).click();
      assert.equal(await counter(telegram).textContent(), `Frame ${frame} of ${FRAMES}`, `the stop ${names[k]}`);
      assert.equal(await stops(telegram).nth(k).getAttribute("aria-selected"), "true");
      assert.equal(await sheet(telegram).getAttribute("aria-labelledby"), await stops(telegram).nth(k).getAttribute("id"));
      assert.equal((await shows(telegram)).stop, names[k]);
    }
    LESSON.says("Use **Back** and **Step** to go through the picture at your own pace, or click one of the dots above the text. The first dot is the text you sent, and each of the others is the text after one more step.");
    assert.equal(await tabStops(telegram.locator(".nz-rail")), 1, "the rail is one Tab stop");
    await stops(telegram).nth(5).focus();
    for (const [key, k] of [["Home", 0], ["ArrowRight", 1], ["ArrowRight", 2], ["ArrowLeft", 1], ["End", 5], ["ArrowRight", 5], ["ArrowLeft", 4]] as [string, number][]) {
      await page.keyboard.press(key);
      assert.equal(await stops(telegram).nth(k).evaluate((e) => e === document.activeElement), true, `${key} goes to ${names[k]}`);
      assert.equal((await shows(telegram)).stop, names[k]);
    }
  });
});

test("the queries table has each query's bytes in every view and mapped back, with the counts and the lengths under it", async () => {
  await onLesson(STILL, async (_page, { telegram }) => {
    await run(telegram);
    const table = queriesBox(telegram).locator("table");
    assert.deepEqual(await table.locator("thead th").allTextContents(), ["query", ...VIEWS, "mapped back"]);
    const all = await htmlTable(table);
    const body = all.slice(0, QUERIES.length);
    assert.deepEqual(body.map((r) => r[0]), QUERIES);
    // The last view and the text as sent, as the lesson's own printed table has them.
    const printed = LESSON.fences("Optional: run it from a terminal", "text")[0].split("\n\n")[2].trim().split("\n").slice(1).map((r) => r.trim().split(/\s{2,}/));
    assert.deepEqual(body.map((r) => [r[STEPS.length + 1], r[STEPS.length + 2], r[0]]), printed);
    // A query has bytes in a view when the view has it, and stays from there on.
    for (let view = 0; view < VIEWS.length; view++) assert.equal(body.filter((r) => r[view + 1] !== "").length, FOUND[view], VIEWS[view]);
    assert.deepEqual(all.slice(QUERIES.length), [
      ["found", ...FOUND.map((n) => `${n} of 6`), ""],
      ["bytes of text", ...BYTES.map(String), String(BYTES[0])],
    ]);
    assert.equal(await telegram.locator(".vt-caption").first().textContent(), "Where each query is in each view, in bytes. The queries went through the same steps as the text.");
    // The column of the view that is drawn is marked, in the rows that have something in it.
    for (const [frame, column] of [[1, 1], [2, 2], [3, 3], [5, 5], [6, 6]]) {
      await seek(telegram, frame);
      const marked = await bodyRows(queriesBox(telegram)).evaluateAll((trs) => trs.map((tr) => [...tr.children].flatMap((td, k) => (td.classList.contains("nz-now") ? [k] : []))));
      assert.deepEqual(marked, body.map((r) => (r[column] ? [column] : [])), `frame ${frame + 1}`);
    }
  });
});

test("the edits table has the 21 edits in the order the steps made them, each with what was there and what came, and its bytes before and after", async () => {
  await onLesson(STILL, async (_page, { telegram }) => {
    await run(telegram);
    const table = editsBox(telegram).locator("table");
    assert.deepEqual(await table.locator("thead th").allTextContents(), ["step", "place before", "was", "place after", "became"]);
    const all = await htmlTable(table);
    LESSON.says("Below that, the first table has the place of every query after every step, and the second one lists all 21 changes.");
    assert.equal(all.length, 21);
    assert.equal(await telegram.locator(".vt-caption").nth(1).textContent(), "21 edits: 2 by invisible, 5 by nfkc, 2 by whitespace and 12 by case-fold. The places are in bytes.");
    assert.deepEqual(VIEWS.slice(1).map((v) => all.filter((r) => r[0] === v).length), EDITS.slice(1));
    // The two deletions, the letter and its accent, the ligature, the no-break space, the line break.
    const row = (r: string[]): string => r.join(" | ");
    assert.equal(row(all[0]), "invisible | 50..52 | SHYU+00AD | 50..50 | nothing");
    assert.equal(row(all[1]), "invisible | 155..158 | ZWSPU+200B | 153..153 | nothing");
    assert.equal(row(all[6]), "nfkc | 202..205 | eU+0065\u25cc\u0301U+0301 | 198..200 | \u00e9U+00E9");
    assert.equal(row(all[3]), "nfkc | 87..90 | \ufb01U+FB01 | 86..88 | fU+0066iU+0069");
    assert.equal(row(all[4]), "nfkc | 118..120 | NBSPU+00A0 | 116..117 | \u00b7U+0020");
    assert.equal(row(all[8]), "whitespace | 149..151 | \u00b7U+0020LFU+000A | 149..150 | \u00b7U+0020");
    assert.equal(row(all[9]), "case-fold | 0..1 | SU+0053 | 0..1 | sU+0073");
    // Before and after, a view and the next: the text is the bytes that stayed and the bytes that came.
    for (let view = 1; view < VIEWS.length; view++) {
      const grown = all.filter((r) => r[0] === VIEWS[view]).reduce((sum, r) => {
        const [a, b] = r[1].split("..").map(Number);
        const [c, d] = r[3].split("..").map(Number);
        return sum + (d - c) - (b - a);
      }, 0);
      assert.equal(BYTES[view - 1] + grown, BYTES[view], `the edits of ${VIEWS[view]} make its length`);
    }
  });
});

test("the sheet is one Tab stop whose arrow keys walk the marked places in the order of the text, and the line under the picture reads each", async () => {
  await onLesson(STILL, async (page, { telegram }) => {
    await run(telegram);
    assert.equal(await tabStops(sheet(telegram)), 1);
    assert.equal(await line(telegram), IDLE);
    /** Walks a frame from its first mark to its last, and gives what each reads. */
    const walk = async (n: number): Promise<string[]> => {
      await seek(telegram, n);
      await sheet(telegram).focus();
      const out: string[] = [];
      for (let i = 0; i < 40; i++) {
        await page.keyboard.press(i % 2 ? "ArrowDown" : "ArrowRight");
        const now = await line(telegram);
        if (now === out[out.length - 1]) break;
        out.push(now);
      }
      return out;
    };
    // The last frame: every edit that hides something, and the six queries, in the order they stand in the text as sent.
    const all = await walk(FRAMES - 1);
    assert.equal(all.length, QUERIES.length + EDITS[1] + EDITS[2] + EDITS[3]);
    const starts = all.map((s) => Number(/^At bytes (\d+) to \d+, the text you sent has|and bytes (\d+) to \d+ of the text you sent\.$/.exec(s)?.slice(1).find(Boolean)));
    assert.deepEqual(starts, [...starts].sort((a, b) => a - b), "in the order of the text you sent");
    const back = all.filter((s) => s.startsWith('"'));
    const table = (await htmlTable(queriesBox(telegram).locator("table"))).slice(0, QUERIES.length);
    const bytes = (cell: string): string => `bytes ${cell.replace("..", " to ")}`;
    const inText = table.map((r) => r).sort((a, b) => Number(a[6].split("..")[0]) - Number(b[6].split("..")[0]));
    assert.deepEqual(
      back,
      inText.map((r) => `"${r[0]}"${r[0] === r[0].toLowerCase() ? "" : `, normalized to "${r[0].toLowerCase()}",`} is ${bytes(r[5])} of the last view and maps back to ${bytes(r[6])} of the text you sent.`),
    );
    await page.keyboard.press("ArrowLeft");
    assert.equal(await line(telegram), all[all.length - 2]);
    await page.keyboard.press("Home");
    assert.equal(await line(telegram), all[0]);
    await page.keyboard.press("End");
    assert.equal(await line(telegram), all[all.length - 1]);
    assert.equal(await reads(telegram).getAttribute("aria-live"), "polite", "what the keys reach is read aloud");
    await page.keyboard.press("Escape");
    assert.equal(await line(telegram), IDLE);
    assert.equal(await reads(telegram).getAttribute("aria-live"), "off");
    // After the first step: the two deletions, and the query that the first one brought.
    assert.deepEqual(await walk(2), [
      '"administration" is found at bytes 43 to 57 of this view. In the text you sent, that is bytes 43 to 59.',
      "invisible deleted a soft hyphen (U+00AD). It was at bytes 50 to 52 of the text you sent.",
      "invisible deleted a zero width space (U+200B). It was at bytes 155 to 158 of the text you sent.",
    ]);
    await page.keyboard.press("Escape");
    const nfkc = await walk(3);
    assert.equal(nfkc.length, FOUND[2] + EDITS[2]);
    assert.ok(nfkc.includes('nfkc changed "\ufb01" (U+FB01) to "fi". It is at bytes 86 to 88 of this view, and was at bytes 89 to 92 of the text you sent.'), nfkc.join("\n"));
  });
});

test("pointing at a query's row, at its mark in the text and at its row in the table reads what the keys read, and lights it in all of them", async () => {
  await onLesson(STILL, async (page, { telegram }) => {
    await run(telegram);
    await seek(telegram, 5);
    const lit = (): Promise<[number[], number[], number[]]> =>
      telegram.locator(".nz-figure").evaluate((f) => {
        const which = (list: Iterable<Element>): number[] => [...list].flatMap((e, i) => (e.classList.contains("lit") ? [i] : []));
        const marks = [...f.querySelectorAll<HTMLElement>(".nz-band.lit")].map((b) => Number(b.dataset.m?.slice(1)));
        return [which(f.querySelectorAll(".nz-q")), [...new Set(marks)], which(f.querySelectorAll('.nz-table[aria-labelledby$="-queries"] tbody tr'))];
      });
    for (let q = 0; q < QUERIES.length; q++) {
      await page.mouse.move(1, 1);
      assert.equal(await line(telegram), IDLE);
      assert.deepEqual(await lit(), [[], [], []]);
      await rows(telegram).nth(q).hover();
      const said = await line(telegram);
      assert.ok(said.startsWith(`"${QUERIES[q]}"`) && said.includes(" of this view. In the text you sent, that is bytes "), said);
      assert.deepEqual(await lit(), [[q], [q], [q]], `${QUERIES[q]}: its row, its mark and its row in the table`);
      await page.mouse.move(1, 1);
      await bodyRows(queriesBox(telegram)).nth(q).hover();
      assert.equal(await line(telegram), said, "its row in the table reads the same");
      await page.mouse.move(1, 1);
      // The third letter of the query in the text: the marks lie under the letters, so the pointer is on a letter.
      await telegram.locator(".nz-text").scrollIntoViewIfNeeded();
      const at = await telegram.locator(".nz-text").evaluate((t, k) => {
        const mark = t.querySelector<HTMLElement>(`.nz-band[data-m="q${k}"]`)!.getBoundingClientRect();
        return [mark.left + 22, mark.top + mark.height / 2] as [number, number];
      }, q);
      await page.mouse.move(at[0], at[1]);
      assert.equal(await line(telegram), said, `${QUERIES[q]}: its letters in the text read the same`);
    }
    await page.mouse.move(1, 1);
    // An edit: on its own row in the table, on whatever frame, its characters light up in the text.
    await editsBox(telegram).scrollIntoViewIfNeeded();
    await bodyRows(editsBox(telegram)).nth(0).hover();
    assert.equal(await line(telegram), "invisible deleted a soft hyphen (U+00AD). It was at bytes 50 to 52 of the text you sent.");
    assert.equal(await telegram.locator(".nz-band.nz-other.lit").count(), 1, "a mark of its own while it is lit");
    await page.mouse.move(1, 1);
    assert.equal(await telegram.locator(".nz-band.nz-other").count(), 0);
    // On the text as sent no step has run yet, and the line says what is there and what the step will do.
    await seek(telegram, 1);
    await editsBox(telegram).scrollIntoViewIfNeeded();
    for (const [row, said] of [
      [0, "At bytes 50 to 52, the text you sent has a soft hyphen (U+00AD), and invisible deletes it."],
      [6, 'At bytes 207 to 210, the text you sent has "e" and a combining acute accent (U+0301), and nfkc changes them to "\u00e9" (U+00E9).'],
      [8, "At bytes 154 to 159, the text you sent has a space, a zero width space (U+200B) and a line break (U+000A). The steps make a space of them."],
      [9, 'At bytes 0 to 1, the text you sent has "S", and case-fold changes it to "s".'],
    ] as [number, string][]) {
      await bodyRows(editsBox(telegram)).nth(row).hover();
      assert.equal(await line(telegram), said);
      await page.mouse.move(1, 1);
    }
  });
});

test("a query that is chosen stays read from frame to frame, a click on it stops the play, and Play lets it go", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { telegram }) => {
    await run(telegram);
    assert.equal(await clockButton(telegram, "play").textContent(), "Pause");
    await rows(telegram).nth(3).click();
    await page.mouse.move(1, 1);
    assert.equal(await clockButton(telegram, "play").textContent(), "Play", "choosing something holds the story");
    const said: string[] = [];
    for (let n = 1; n < FRAMES; n++) {
      await seek(telegram, n);
      said.push(await line(telegram));
    }
    assert.deepEqual(said, [
      '"Phileas Fogg" isn\'t found in the text you sent. It is found after nfkc.',
      '"Phileas Fogg" isn\'t found in this view. It is found after nfkc.',
      '"Phileas Fogg" is found at bytes 109 to 121 of this view. In the text you sent, that is bytes 113 to 126.',
      '"Phileas Fogg" is found at bytes 109 to 121 of this view. In the text you sent, that is bytes 113 to 126.',
      '"Phileas Fogg", normalized to "phileas fogg", is found at bytes 109 to 121 of this view. In the text you sent, that is bytes 113 to 126.',
      '"Phileas Fogg", normalized to "phileas fogg", is bytes 109 to 121 of the last view and maps back to bytes 113 to 126 of the text you sent.',
    ]);
    await seek(telegram, 2);
    await clockButton(telegram, "play").click();
    assert.equal(await line(telegram), IDLE);
  });
});

test("the queries table and the edits table are each one Tab stop whose arrow keys walk their rows as pointing does", async () => {
  await onLesson(STILL, async (page, { telegram }) => {
    await run(telegram);
    for (const [name, box] of [["queries", queriesBox(telegram)], ["edits", editsBox(telegram)]] as [string, Locator][]) {
      assert.equal(await box.count(), 1);
      await oneTableStop(page, box, name);
      await walkTable(page, box, bodyRows(box), reads(telegram), name);
      assert.equal(await line(telegram), IDLE, `Escape on the ${name} table gives back the idle line`);
    }
  });
});

test("Show the call lists the text and the four steps, and Run sends the text once and each query once, all with the same steps", async () => {
  await onLesson(STILL, async (page, { telegram }) => {
    const shown = await shownCall(telegram);
    assert.match((await telegram.locator(".turbo-call-body p code").first().textContent()) ?? "", /^turbo\.result\.v1\.AnalysisService\/AnalyzeDocumentProgressive$/);
    assert.equal(shown.get("steps"), `[${STEPS.map((s) => `"${s}"`).join(", ")}]`);
    assert.equal(shown.get("model"), "not set", "no model");
    const sent = calls(page, METHOD);
    await run(telegram);
    const requests = sent.bodies.map((b) => fromBinary(AnalyzePipelineRequestSchema, message(b, true)));
    assert.deepEqual(requests.map((r) => r.text), [TEXT, ...QUERIES], "the text, then each query in a call of its own");
    assert.equal(enc.encode(requests[0].text).length, BYTES[0]);
    for (const r of requests) {
      assert.deepEqual(r.steps, STEPS);
      assert.equal(r.model, "");
      assert.equal(r.typedResult?.view, STEPS.length);
      assert.equal(r.typedResult?.offsets, OffsetMode.UTF8);
    }
    LESSON.says("That works because the query went through the same four steps, in a separate call.");
  });
});

test("Leave them as typed sends the text alone, and a query that a step takes away again says after which step it was lost", async () => {
  await onLesson(STILL, async (page, { telegram }) => {
    await queriesChoice(telegram).selectOption({ label: "Leave them as typed" });
    const sent = calls(page, METHOD);
    await run(telegram);
    assert.equal(sent.count(), 1);
    assert.match((await status(telegram).textContent()) ?? "", /^Answered in /);
    assert.equal(await telegram.locator(".vt-caption").first().textContent(), "Where each query is in each view, in bytes. The queries were looked for as you typed them.");
    await seek(telegram, 5);
    const now = await shows(telegram);
    assert.deepEqual(now.lost, [3]);
    assert.equal(now.since[3], "lost after case-fold");
    assert.equal(now.count, "5 of 6");
    assert.equal(await narration(telegram).textContent(), 'The step case-fold made 12 edits. Now "londres" is found, but "Phileas Fogg" is no longer found. That makes 5 of 6.');
    await rows(telegram).nth(3).hover();
    assert.equal(await line(telegram), '"Phileas Fogg" isn\'t found in this view. It was lost after case-fold.');
    await page.mouse.move(1, 1);
    // The way back has the five that the last view has.
    await seek(telegram, FRAMES - 1);
    assert.equal(await narration(telegram).textContent(), "This is the text as you sent it, with the 5 queries that were found mapped back to their places in it.");
    assert.equal((await shows(telegram)).since[3], "lost after case-fold");
    await rows(telegram).nth(3).hover();
    assert.equal(await line(telegram), '"Phileas Fogg" isn\'t found in the last view. It was lost after case-fold.');
  });
});

test("what the block cannot run is refused with a sentence that says why: a step that does not normalize before anything is sent, a step nobody has by the server", async () => {
  await onLesson(STILL, async (page, { telegram }) => {
    const sent = calls(page, METHOD);
    const refused = async (): Promise<string> => {
      await press(telegram);
      return (await status(telegram).textContent()) ?? "";
    };
    await fill(telegram, { steps: ["turbo:normalize", "turbo-tokenize:uax29-untyped"] });
    assert.match(await refused(), /^This block could not make its call, and nothing was sent: "turbo-tokenize:uax29-untyped" is not a normalization step\. Their names start with turbo:normalize, as in turbo:normalize:nfkc$/);
    await fill(telegram, { steps: Array.from({ length: 9 }, () => "turbo:normalize:nfc") });
    assert.match(await refused(), /there are 9 steps, and a call takes at most 8 normalization steps/);
    await fill(telegram, { steps: STEPS, queries: Array.from({ length: 21 }, (_, i) => `word${i}`) });
    assert.match(await refused(), /there are 21 queries, and a run takes at most 20/);
    await fill(telegram, { queries: QUERIES, text: "a".repeat(2001) });
    assert.match(await refused(), /the text has 2001 characters, and this block draws at most 2000/);
    assert.equal(sent.count(), 0, "nothing was sent for any of these");
    await fill(telegram, { text: LINES.join("\n"), steps: ["turbo:normalize:umlauts"] });
    await press(telegram);
    assert.match((await failedWith(telegram).textContent()) ?? "", /^[A-Z_]+: .*turbo:normalize:umlauts/, "the server's own words");
    assert.ok(sent.count() > 0);
    // Each box can be put back, and the block runs again.
    for (let k = 0; k < (await resets(telegram).count()); k++) if (await resets(telegram).nth(k).isVisible()) await resets(telegram).nth(k).click();
    await run(telegram);
    assert.equal((await shows(telegram)).count, "6 of 6");
  });
});

test("an empty box turns Run off and sends nothing", async () => {
  await onLesson(STILL, async (page, { telegram }) => {
    const sent = calls(page, METHOD);
    for (let k = 0; k < 3; k++) {
      const was = await boxes(telegram).nth(k).inputValue();
      await boxes(telegram).nth(k).fill("  \n ");
      assert.equal(await telegram.locator("button.turbo-run").isDisabled(), true, `box ${k + 1}`);
      await boxes(telegram).nth(k).press("Control+Enter");
      await boxes(telegram).nth(k).fill(was);
      assert.equal(await telegram.locator("button.turbo-run").isDisabled(), false);
    }
    await page.waitForTimeout(300);
    assert.equal(sent.count(), 0);
  });
});

test("a text with nothing hidden has no frame for labels, one query is spoken of as one, and a query nobody finds is not mapped back", async () => {
  await onLesson(STILL, async (_page, { telegram }) => {
    await fill(telegram, { text: "Il file.", queries: ["file"], steps: ["turbo:normalize:case-fold"] });
    await run(telegram);
    assert.equal(await note(telegram), "The server answered: 8 bytes sent, 1 view made with 1 edit. The query is found in the last view.");
    assert.deepEqual(await narrations(telegram), [
      "This is the text you sent, as a screen shows it. The query is found in it.",
      "The step case-fold made 1 edit. The query is still found.",
      "This is the text as you sent it, with the query mapped back to its place in it.",
    ]);
    await fill(telegram, { queries: ["voleur"] });
    await run(telegram);
    assert.equal(await note(telegram), "The server answered: 8 bytes sent, 1 view made with 1 edit. The query isn't found in the last view.");
    assert.equal(await frameCount(telegram), 2, "no way back");
    assert.deepEqual(await stops(telegram).locator(".nz-name").allTextContents(), ["as sent", "case-fold"]);
  });
});

test("a second Run while the first picture plays leaves one picture", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { telegram }) => {
    await run(telegram);
    await press(telegram);
    await telegram.locator(".turbo-answer .turbo-clock").waitFor();
    await page.waitForTimeout(500);
    for (const [part, want] of [[".nz-figure", 1], [".nz-rail", 1], ["section.nz-sheet", 1], [".turbo-clock", 1], ["table", 2]] as [string, number][]) {
      assert.equal(await telegram.locator(`.turbo-answer ${part}`).count(), want, part);
    }
  });
});

test("with motion a step's characters move, its edits and its finds are marked, and then the rows are checked: nothing that left stays on the page", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { telegram }) => {
    await run(telegram);
    await clockButton(telegram, "play").click();
    await seek(telegram, 1);
    await clockButton(telegram, "step").click();
    // The view is there at once for a screen reader, the row is checked when the mark has come.
    assert.equal((await shows(telegram)).on.length, 0, "not yet");
    assert.ok((await telegram.locator(".nz-face.out").count()) > 0, "what is deleted is on its way out");
    await page.waitForTimeout(2200);
    const now = await shows(telegram);
    assert.deepEqual([now.on, now.count], [[0], "1 of 6"]);
    assert.equal(await telegram.locator(".nz-face.out").count(), 0);
    assert.equal(await telegram.locator(".nz-c > .nz-face").count(), await telegram.locator(".nz-c:has(> .nz-face)").count(), "one face to a cell");
    // The drawn text is the view's, with a label for what it still hides.
    assert.match(now.text, /administration centrale/);
  });
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px after Run the page does not scroll sideways, every control is in its block, and each table scrolls in its own box (${colorScheme})`, async () => {
    await onLesson({ width: 390, height: 844, colorScheme, reducedMotion: "reduce" }, async (page, { telegram }) => {
      await run(telegram);
      const [wide, window] = await widths(page);
      assert.ok(wide <= window, `the page is ${wide} px wide in a window of ${window} px`);
      assert.deepEqual(await outsideBlocks(page), []);
      // The rail's names fit, none over its neighbour.
      const names = await stops(telegram).locator(".nz-name").evaluateAll((all) => all.slice(0, -1).map((e) => e.getBoundingClientRect()).map((r) => [r.left, r.right]));
      for (let k = 1; k < names.length; k++) assert.ok(names[k][0] >= names[k - 1][1] - 0.5, `the name of stop ${k + 1} is clear of the one before it: ${names[k - 1]} and ${names[k]}`);
      if (SHOTS) await telegram.screenshot({ path: `${SHOTS}/learn-normalization-phone-${colorScheme}.png` });
    });
  });
}

test("at 1280 px neither table is wider than its box", async () => {
  await onLesson({ width: 1280, height: 800, reducedMotion: "reduce" }, async (_page, { telegram }) => {
    await run(telegram);
    for (const box of [queriesBox(telegram), editsBox(telegram)]) {
      const [wide, room] = await box.evaluate((s) => [s.scrollWidth, s.clientWidth]);
      assert.ok(wide <= room + 1, `${await box.getAttribute("aria-label")}: ${wide} px in a box of ${room} px`);
    }
  });
});
