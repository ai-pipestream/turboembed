// The lesson "Numbers, dates, money and quantities" in a real browser
// against the runner's own server (scripts/e2e-web.sh): the page, and
// the mechanics of its first block, `run values`. Both blocks call the
// server with named steps and no model, so the runner's small stack
// answers them as a reader's server would, and nothing here is skipped.
// learn-values-filters.test.ts holds the second block, and
// learn-values-numbers.test.ts the lesson's numbers.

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
  firstScreen,
  frameCount,
  htmlTable,
  lessonText,
  litRows,
  message,
  narration,
  narrations,
  oneTableStop,
  open,
  openLesson,
  outsideBlocks,
  pictureLeft,
  pointedRow,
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
const PATH = "/learn/values/numbers-dates-money";
const LESSON = lessonText(PATH);
const METHOD = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";

const LINES = LESSON.runs[0].lines.get("text") ?? [];
const TEXT = LINES.join("\n");
const enc = new TextEncoder();
const dec = new TextDecoder();
/** The bytes `a..b` of the lesson's text, as text. */
const cut = (text: string, span: string): string => {
  const [a, b] = span.split("..").map(Number);
  return dec.decode(enc.encode(text).subarray(a, b));
};

/** The lesson's table of mentions, under "From words to values". */
const MENTIONS = LESSON.table("From words to values", 1);
/** The summary line the lesson prints for the values program, which is the block's note. */
const SUMMARY = LESSON.fences("Optional: run it from a terminal", "text")[0].split("\n")[0];
/** The frames of the story: the text, one per kind of value in the order the lesson takes them, and the closing frame. */
const FRAMES = 7;
/** The kinds, in the order of the lesson's sections and of the story's frames. */
const KINDS = ["number", "money", "quantity", "date", "time"] as const;
type Kind = (typeof KINDS)[number];
/** What the page's legend calls each kind. */
const KIND_NAMES: Record<Kind, string> = { number: "a number", money: "an amount of money", quantity: "a quantity", date: "a date", time: "a time" };

/**
 * A mention's kind from its row of the lesson's table, as the lesson's
 * words have it: money, else a quantity, else a date (a date column, or
 * a time that is a day), else a time, else a number.
 */
function kindOf(row: string[]): Kind {
  const [, , , , money, quantity, date, time] = row;
  if (money) return "money";
  if (quantity) return "quantity";
  if (date || /^(\d{4}|XXXX)-\d\d-\d\d$/.test(time)) return "date";
  if (time) return "time";
  return "number";
}

interface Blocks {
  values: Locator;
  filters: Locator;
}

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onLesson(o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find: Find = await openLesson(page, BASE, PATH, 2);
    await body(page, { values: find("values"), filters: find("filters") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const notice = (values: Locator): Locator => values.locator(".vl-notice");
/** The reading line under the clock; its hidden copy, which keeps its room, is a `p.vt-room` beside it. */
const reads = (values: Locator): Locator => values.locator(".vt-reads-box > p.vt-reads");
const IDLE = "Point at a mention, or focus the text and use the arrow keys, to see what each step found there.";
const ledgerRows = (values: Locator): Locator => values.locator("ol.vl-ledger > li.vl-row");
const mentionTable = (values: Locator): Locator => values.locator('.vt-tables table[aria-labelledby$="-mentions"]');
const annotationTable = (values: Locator): Locator => values.locator('.vt-tables table[aria-labelledby$="-annotations"]');
const mentionBox = (values: Locator): Locator => values.locator('div.turbo-scroll[aria-label="The mentions, one per row"]');
const annotationBox = (values: Locator): Locator => values.locator('div.turbo-scroll[aria-label="The annotations, one per row"]');

/** What a frame of the figure shows: the ledger rows on, the kinds of the mentions' own marks drawn, the inner number marks drawn, and whether the stamp is on. */
async function shows(values: Locator): Promise<{ rows: number; own: string[]; inner: number; stamp: boolean }> {
  return values.locator(".vl-stage").evaluate((s) => ({
    rows: s.querySelectorAll("li.vl-row.on").length,
    own: [...new Set([...s.querySelectorAll(".vl-mark:not(.vl-inner):not(.gone)")].map((g) => [...g.classList].find((c) => c.startsWith("vl-k-"))?.slice(5) ?? ""))].sort(),
    inner: s.querySelectorAll(".vl-mark.vl-inner:not(.gone)").length,
    stamp: s.querySelector(".vl-stamp")?.classList.contains("on") ?? false,
  }));
}

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the values lesson opens with its two run blocks on, nothing missing, each with the lesson's caption before any Run, and no error (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, blocks) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Numbers, dates, money and quantities");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 2);
        assert.deepEqual(LESSON.runs.map((r) => r.name), ["values", "filters"]);
        // The lesson needs no model, so the page lists nothing as missing.
        assert.ok(!/^needs:/m.test(LESSON.text), "the lesson names no needs");
        LESSON.says("This lesson needs no model.");
        assert.equal(await page.locator(".need-why, ul.lesson-missing, .unmet").count(), 0);
        for (const [k, block] of [blocks.values, blocks.filters].entries()) {
          assert.equal(await block.getAttribute("data-turbo-live"), "on");
          assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
          assert.equal(await block.locator(".turbo-off").count(), 0);
          assert.equal(await block.locator(".turbo-answer").evaluate((a) => a.childElementCount), 0, "nothing is drawn before Run");
          // The caption is under the block; the picture stands in for a block that cannot run, so a live block keeps it hidden.
          const caption = block.locator(":scope > figcaption");
          assert.equal(((await caption.textContent()) ?? "").trim(), LESSON.captions[k]);
          assert.equal(await caption.isVisible(), true);
          const img = block.locator(".turbo-fallback img");
          assert.equal(await img.getAttribute("src"), `/learn/${LESSON.runs[k].lines.get("image")?.[0]}`);
          assert.equal(await img.getAttribute("alt"), LESSON.captions[k]);
          assert.equal(await img.isVisible(), false, "a block that runs shows its boxes, not its picture");
        }
        assert.deepEqual(
          LESSON.runs.map((r) => r.lines.get("image")?.[0]),
          ["figures/values-ledger.webp", "figures/values-calendar.webp"],
        );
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
    assert.deepEqual(await page.locator("article.lesson h2").allTextContents(), LESSON.headings);
    const blocks = page.locator("figure.turbo-block");
    assert.equal(await blocks.count(), 2);
    for (let k = 0; k < 2; k++) {
      const img = blocks.nth(k).locator(".turbo-fallback img");
      await page.waitForFunction((e) => (e as HTMLImageElement).complete, await img.elementHandle());
      assert.ok(await img.evaluate((e) => (e as HTMLImageElement).naturalWidth > 0), `block ${k + 1}'s picture did not load: ${await img.getAttribute("src")}`);
      assert.equal(await img.isVisible(), true);
      assert.equal(await img.getAttribute("alt"), LESSON.captions[k]);
      assert.equal(((await blocks.nth(k).locator(":scope > figcaption").textContent()) ?? "").trim(), LESSON.captions[k]);
    }
  } finally {
    await browser.close();
  }
});

for (const [width, height] of [[1280, 800], [390, 844]]) test(`the first Run button is on the first screen at ${width} by ${height}`, async () => {
  await onLesson({ width, height }, async (page, { values }) => {
    const at = await firstScreen(page, values);
    assert.equal(at.scrollY, 0);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
  });
});

test("the values block's box holds the lesson's four lines", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { values }) => {
    assert.equal(LINES.length, 4);
    assert.equal(await boxes(values).count(), 1);
    assert.equal(await boxes(values).inputValue(), TEXT);
  });
});

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  test(`Run on the values block answers with the lesson's summary line and 7 frames (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, async () => {
    await onLesson({ width: 1280, height: 800, reducedMotion }, async (_page, { values }) => {
      await run(values);
      assert.match((await status(values).textContent()) ?? "", /^Answered in \d+(\.\d+)? m?s, measured in this browser: the round trip through the workbench\.$/);
      assert.equal(await note(values), SUMMARY);
      assert.equal(await frameCount(values), FRAMES);
      if (reducedMotion === "reduce") {
        // The figure opens on its last frame, with no Play.
        assert.equal(await counter(values).textContent(), `Frame ${FRAMES} of ${FRAMES}`);
        assert.equal(await clockButton(values, "play").isVisible(), false);
        assert.equal(await clockButton(values, "step").isDisabled(), true);
        assert.equal(await scrubber(values).inputValue(), String(FRAMES - 1));
      } else {
        assert.equal(await clockButton(values, "play").textContent(), "Pause", "it plays after Run");
        assert.equal(await counter(values).textContent(), `Frame 1 of ${FRAMES}`);
      }
    });
  });
}

test("the values figure plays by itself; Pause, Step, Back and the scrubber move it a frame at a time; the narration is a status that changes every frame", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { values }) => {
    await run(values);
    const play = clockButton(values, "play");
    assert.equal(await play.textContent(), "Pause");
    assert.equal(await ticked(values, `Frame 1 of ${FRAMES}`, 20000), `Frame 2 of ${FRAMES}`);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    const paused = (await counter(values).textContent()) ?? "";
    await page.waitForTimeout(4500);
    assert.equal(await counter(values).textContent(), paused, "paused, the clock stays");
    await seek(values, 2);
    await clockButton(values, "step").click();
    assert.equal(await counter(values).textContent(), `Frame 4 of ${FRAMES}`);
    await clockButton(values, "back").click();
    assert.equal(await counter(values).textContent(), `Frame 3 of ${FRAMES}`);
    const said = await narrations(values);
    assert.equal(said.length, FRAMES);
    said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
    for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
    assert.equal(await values.locator("p.turbo-says[role=status]").count(), 1, "one narration, a status; its room is kept by hidden copies");
    assert.equal(await narration(values).count(), 1);
    await seek(values, 0);
    assert.equal(await clockButton(values, "back").isDisabled(), true);
    await seek(values, FRAMES - 1);
    assert.equal(await clockButton(values, "step").isDisabled(), true);
    // Play takes the story up again from where it is.
    await seek(values, 1);
    await play.click();
    assert.equal(await ticked(values, `Frame 2 of ${FRAMES}`, 20000), `Frame 3 of ${FRAMES}`);
  });
});

test("the first frame is the notice alone, the last has the 12 rows and the stamp with the document date, and stepping back takes rows away again", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { values }) => {
    await run(values);
    const date = /The document date is (\d{4}-\d\d-\d\d)\.$/.exec(SUMMARY)?.[1] ?? "";
    assert.equal(date, "1872-10-02");
    let now = await shows(values);
    assert.deepEqual(now, { rows: MENTIONS.length, own: [...new Set(MENTIONS.map(kindOf))].sort(), inner: 0, stamp: true });
    assert.equal(MENTIONS.length, 12);
    assert.equal(await values.locator(".vl-stamp .vl-stamp-date").textContent(), date);
    assert.equal(await ledgerRows(values).count(), 12, "a row per mention");
    // Back from the last frame: the times frame keeps all 12 rows, the dates frame before it has the time's row not yet.
    const times = MENTIONS.filter((m) => kindOf(m) === "time").length;
    await clockButton(values, "back").click();
    assert.equal((await shows(values)).rows, 12, "one Back leaves 12 rows");
    await clockButton(values, "back").click();
    assert.equal((await shows(values)).rows, 12 - times, "two Backs leave the rows before the times'");
    assert.equal(12 - times, 11);
    await seek(values, 0);
    await page.waitForTimeout(50);
    now = await shows(values);
    assert.deepEqual(now, { rows: 0, own: [], inner: 0, stamp: false }, "the first frame shows the notice alone");
    assert.match((await narration(values).textContent()) ?? "", new RegExp(`^The text as it was sent: ${enc.encode(TEXT).length} bytes\\.`));
  });
});

test("each frame shows the marks and the rows of the kinds that have arrived by then and no others, and the legend names exactly the kinds there are", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { values }) => {
    // The lesson takes the kinds in this order, a section each.
    assert.deepEqual(
      LESSON.headings.slice(1, 6).map((h) => h.split(":")[0]),
      ["Numbers", "Money", "Quantities", "Dates", "Times"],
    );
    await run(values);
    const kinds = MENTIONS.map(kindOf);
    const numbersIn = MENTIONS.map((m) => (m[3] ? m[3].split(", ").length : 0));
    for (let n = 0; n < FRAMES; n++) {
      await seek(values, n);
      const arrived: Kind[] = n === 0 ? [] : KINDS.slice(0, Math.min(n, KINDS.length));
      const want = {
        rows: kinds.filter((k) => arrived.includes(k)).length,
        own: [...new Set(kinds.filter((k) => arrived.includes(k)))].sort(),
        // From the numbers frame on, a number inside a mention whose kind has not arrived has a mark of its own.
        inner: n === 0 ? 0 : kinds.reduce((s, k, i) => s + (k !== "number" && !arrived.includes(k) ? numbersIn[i] : 0), 0),
        stamp: arrived.includes("date"),
      };
      assert.deepEqual(await shows(values), want, `frame ${n + 1}`);
    }
    // The numbers frame marks all 13 numbers, one mark each.
    await seek(values, 1);
    const marked = await values.locator(".vl-mark:not(.gone)").count();
    assert.equal(marked, numbersIn.reduce((a, b) => a + b, 0));
    assert.equal(marked, 13);
    LESSON.says("Press **Back** until it says `Frame 2 of 7`, and you see what this step found: all 13 numbers are underlined.");
    const legend = await values.locator(".vl-legend .vl-key").allTextContents();
    assert.deepEqual(legend, KINDS.filter((k) => kinds.includes(k)).map((k) => KIND_NAMES[k]));
  });
});

test("the mentions table is the lesson's table cell for cell, and the annotations table has the 27 annotations and the document date in layer order", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { values }) => {
    await run(values);
    assert.deepEqual(await htmlTable(mentionTable(values)), MENTIONS);
    assert.deepEqual(await mentionTable(values).locator("thead th").allTextContents(), ["#", "bytes", "as written", "number", "money", "quantity", "date", "time"]);
    for (const m of MENTIONS) assert.equal(cut(TEXT, m[1]), m[2], `mention ${m[0]} is the bytes ${m[1]} of the text`);
    const rows = await htmlTable(annotationTable(values));
    LESSON.says("That makes 27 annotations and one document date.");
    assert.equal(rows.length, 27 + 1, "27 annotations and the row of the document date");
    assert.deepEqual(await values.locator(".vt-caption").allTextContents(), ["12 mentions in 414 bytes.", "27 annotations and the document date."]);
    const layers = rows.map((r) => r[0]);
    const order = ["turbo:numbers", "turbo:money", "turbo:quantities", "turbo:temporal", "turbo:document-date", "turbo:times"];
    assert.deepEqual([...new Set(layers)], order, "the layers in the order of the steps");
    assert.deepEqual(order.map((l) => layers.filter((x) => x === l).length), [13, 4, 3, 2, 1, 5]);
    for (const [layer, bytes, written] of rows) assert.equal(cut(TEXT, bytes), written, `${layer} at ${bytes}`);
  });
});

test("the notice is one Tab stop: Right and Down, Left and Up walk the 12 mentions, Home and End, Escape lets go, and the reading line is true of each mention", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { values }) => {
    await run(values);
    assert.equal(await tabStops(notice(values)), 1, "the notice holds one Tab stop");
    // Tab from Run reaches the notice.
    await values.locator("button.turbo-run").focus();
    let reached = false;
    for (let i = 0; i < 20 && !reached; i++) {
      await page.keyboard.press("Tab");
      reached = await notice(values).evaluate((n) => document.activeElement === n);
    }
    assert.ok(reached, "Tab reaches the notice");
    assert.equal(await reads(values).textContent(), IDLE);
    const annotations = await htmlTable(annotationTable(values));
    const line = async (): Promise<string> => (await reads(values).textContent()) ?? "";
    const lit = (): Promise<string[]> => values.locator(".vl-notice .vl-m.lit").evaluateAll((ms) => [...new Set(ms.map((m) => (m as HTMLElement).dataset.m ?? ""))]);
    for (const [k, m] of MENTIONS.entries()) {
      await page.keyboard.press(k % 2 ? "ArrowDown" : "ArrowRight");
      const said = await line();
      assert.ok(said.startsWith(`"${m[2]}" at bytes ${m[1].replace("..", " to ")}: `), `mention ${k + 1}: ${said}`);
      // Every value of the mention's row is read, and nothing that is not in it.
      for (const cell of m.slice(3)) for (const v of cell ? cell.split(", ") : []) assert.ok(said.includes(v), `mention ${k + 1} reads ${v}: ${said}`);
      const [a, b] = m[1].split("..").map(Number);
      const ambiguous = annotations.some((r) => r[0] === "turbo:times" && r[3].includes("ambiguous") && Number(r[1].split("..")[0]) >= a && Number(r[1].split("..")[1]) <= b);
      assert.equal(said.includes(", marked ambiguous"), ambiguous, `mention ${k + 1}: the line says so when the time is ambiguous`);
      assert.equal(said.includes("the amount"), m[4] !== "");
      assert.equal(said.includes("the quantit"), m[5] !== "");
      assert.equal(said.includes("the date"), m[6] !== "");
      assert.equal(/the time |a time with no value/.test(said), m[7] !== "");
      assert.deepEqual(await lit(), [String(k)], `mention ${k + 1} alone is lit`);
      assert.deepEqual(await ledgerRows(values).evaluateAll((rs) => rs.flatMap((r, i) => (r.classList.contains("lit") ? [i] : []))), [k], `the ledger row of mention ${k + 1} is lit`);
    }
    const last = await line();
    await page.keyboard.press("ArrowRight");
    assert.equal(await line(), last, "Right on the last mention stays there");
    await page.keyboard.press("ArrowLeft");
    assert.ok((await line()).startsWith(`"${MENTIONS[10][2]}" at`));
    await page.keyboard.press("ArrowUp");
    assert.ok((await line()).startsWith(`"${MENTIONS[9][2]}" at`));
    await page.keyboard.press("Home");
    assert.ok((await line()).startsWith(`"${MENTIONS[0][2]}" at`));
    await page.keyboard.press("End");
    assert.equal(await line(), last);
    await page.keyboard.press("Escape");
    assert.equal(await line(), IDLE, "Escape lets go");
    assert.deepEqual(await lit(), []);
    // Tab leaves the notice.
    await page.keyboard.press("Tab");
    assert.equal(await notice(values).evaluate((n) => n.contains(document.activeElement)), false);
  });
});

test("pointing at a mention, at its ledger row, at its mentions row and at its annotations rows reads what the keys read", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { values }) => {
    await run(values);
    const line = async (): Promise<string> => (await reads(values).textContent()) ?? "";
    const annotations = await htmlTable(annotationTable(values));
    for (const k of [0, 3, 6, 8, 11]) {
      await notice(values).focus();
      await page.keyboard.press("Home");
      for (let i = 0; i < k; i++) await page.keyboard.press("ArrowRight");
      const keyed = await line();
      await page.keyboard.press("Escape");
      await page.mouse.move(1, 1);
      assert.equal(await line(), IDLE);
      await values.locator(`.vl-notice .vl-m[data-m="${k}"]`).first().hover();
      assert.equal(await line(), keyed, `pointing at mention ${k + 1} in the notice`);
      await page.mouse.move(1, 1);
      assert.equal(await line(), IDLE, "the line goes back when the pointer leaves");
      await values.locator(`ol.vl-ledger > li.vl-row[data-m="${k}"]`).hover();
      assert.equal(await line(), keyed, `pointing at mention ${k + 1}'s ledger row`);
      assert.equal(await pointedRow(page, mentionTable(values).locator("tbody tr"), k, reads(values)), keyed, `pointing at mention ${k + 1}'s row of the mentions table`);
      const [a, b] = MENTIONS[k][1].split("..").map(Number);
      const mine = annotations.flatMap((r, i) => {
        const [s, e] = r[1].split("..").map(Number);
        return s >= a && e <= b ? [i] : [];
      });
      assert.ok(mine.length > 0);
      for (const i of mine) assert.equal(await pointedRow(page, annotationTable(values).locator("tbody tr"), i, reads(values)), keyed, `pointing at annotations row ${i + 1}, of mention ${k + 1}`);
      await page.mouse.move(1, 1);
    }
    // A click holds the mention after the pointer leaves, until Escape.
    await values.locator('.vl-notice .vl-m[data-m="2"]').first().click();
    await page.mouse.move(1, 1);
    assert.ok((await line()).startsWith(`"${MENTIONS[2][2]}" at`));
    await notice(values).focus();
    await page.keyboard.press("Escape");
    assert.equal(await line(), IDLE);
  });
});

test("the mentions table and the annotations table are each one Tab stop whose arrow keys walk their rows as pointing does", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { values }) => {
    await run(values);
    for (const [name, box, table] of [
      ["mentions", mentionBox(values), mentionTable(values)],
      ["annotations", annotationBox(values), annotationTable(values)],
    ] as [string, Locator, Locator][]) {
      assert.equal(await box.count(), 1, `one box for the ${name} table`);
      assert.equal(await box.locator("table").evaluate((t, other) => t === other, await table.elementHandle()), true);
      await oneTableStop(page, box, name);
      // The row walked to is lit alone: in the annotations table it has its own mark over the light of its mention's rows.
      await walkTable(page, box, table.locator("tbody tr"), reads(values), name);
      await pictureLeft(page, values.locator(".vl-notice"), box, table.locator("tbody tr"), reads(values), name);
      assert.equal(await reads(values).textContent(), IDLE, `Escape on the ${name} table gives back the idle line`);
    }
    // A row walked to in the annotations table lights its mention, and so every annotation of that mention: the rows of one
    // mention light together, as pointing at any of them does, and the row walked to has a mark of its own.
    const rows = annotationTable(values).locator("tbody tr");
    const kin = (): Promise<number[]> => rows.evaluateAll((rs) => rs.flatMap((r, i) => (r.classList.contains("vl-kin") ? [i] : [])));
    const selected = (): Promise<number[]> => rows.evaluateAll((rs) => rs.flatMap((r, i) => (r.getAttribute("aria-selected") === "true" ? [i] : [])));
    /** What marks a row: its light and its bar, as drawn. */
    const looks = (i: number): Promise<string> => rows.nth(i).evaluate((r) => `${getComputedStyle(r).backgroundColor} ${getComputedStyle(r.firstElementChild as Element).boxShadow}`);
    const all = await htmlTable(annotationTable(values));
    const mentionOf = (i: number): number => {
      const [s, e] = all[i][1].split("..").map(Number);
      return MENTIONS.findIndex((m) => {
        const [a, b] = m[1].split("..").map(Number);
        return s >= a && e <= b;
      });
    };
    const together = (i: number): number[] => all.flatMap((_, j) => (mentionOf(j) === mentionOf(i) ? [j] : []));
    const want = new Map<number, string>();
    for (const i of [0, 1, all.length - 1]) want.set(i, await pointedRow(page, rows, i, reads(values)));
    await page.mouse.move(1, 1);
    await annotationBox(values).focus();
    // Rows 1 and 2 are both annotations of `2 October 1872`: the walk from one to the other moves the mark, and the line stays the mention's.
    assert.equal(mentionOf(0), mentionOf(1));
    const drawn: string[] = [];
    for (const [key, i] of [["ArrowDown", 0], ["ArrowDown", 1], ["End", all.length - 1], ["Home", 0]] as [string, number][]) {
      await page.keyboard.press(key);
      assert.deepEqual(await kin(), together(i), `${key} on the annotations table lights the annotations of row ${i + 1}'s mention`);
      assert.deepEqual(await litRows(rows), [i], `${key} on the annotations table marks row ${i + 1} alone`);
      assert.deepEqual(await selected(), [i], `row ${i + 1} is the one selected`);
      assert.equal(await reads(values).textContent(), want.get(i), `${key} on the annotations table reads row ${i + 1} as pointing at it does`);
      if (drawn.length < 2) drawn.push(`${await looks(0)} | ${await looks(1)}`);
    }
    assert.notEqual(drawn[0], drawn[1], "the step from row 1 to row 2 changes what is drawn");
    assert.notEqual(await looks(0), await looks(1), "the row walked to does not look like the other row of its mention");
    await page.keyboard.press("Escape");
    assert.equal(await reads(values).textContent(), IDLE, "Escape on the annotations table gives back the idle line");
    assert.deepEqual([await litRows(rows), await kin(), await selected()], [[], [], []]);
  });
});

test("Show the call lists the method, the steps in the lesson's order and the text, and the request sent holds the six steps and the 414 bytes", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { values }) => {
    const steps = LESSON.table("From words to values", 0).map((r) => r[0].replaceAll("`", ""));
    assert.equal(steps.length, 6);
    const call = await shownCall(values);
    assert.match((await values.locator(".turbo-call-body p code").first().textContent()) ?? "", /^turbo\.result\.v1\.AnalysisService\/AnalyzeDocumentProgressive$/);
    // The panel lists four of a long list by name and counts the rest.
    assert.equal(call.get("steps"), `[${steps.slice(0, 4).map((s) => `"${s}"`).join(", ")}, \u2026 6 in all]`);
    assert.equal(call.get("text"), `"${TEXT.slice(0, 79)}\u2026"`);
    assert.equal(call.get("doc_id"), '"lesson"');
    assert.equal(call.get("model"), "not set", "no model");
    const sent = calls(page, METHOD);
    await run(values);
    assert.equal(sent.count(), 1, "Run sends one call");
    const request = fromBinary(AnalyzePipelineRequestSchema, message(sent.bodies[0], true));
    assert.deepEqual(request.steps, steps);
    assert.equal(request.text, TEXT);
    assert.equal(enc.encode(request.text).length, 414);
    LESSON.says("To a program, the notice is 414 bytes of text.");
    assert.equal(request.docId, "lesson");
    assert.equal(request.model, "");
    assert.equal(request.typedResult?.view, 0);
    assert.equal(request.typedResult?.offsets, OffsetMode.UTF8);
  });
});

test("an empty box turns Run off, says what is missing and sends nothing, and The lesson's own brings the text back after an edit", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { values }) => {
    const sent = calls(page, METHOD);
    for (const empty of ["", "  \n   "]) {
      await boxes(values).fill(empty);
      assert.equal(await values.locator("button.turbo-run").isDisabled(), true);
      assert.equal(await status(values).textContent(), "Write at least one line to run.");
      await values.locator("button.turbo-run").click({ force: true });
      await boxes(values).press("Control+Enter");
    }
    await page.waitForTimeout(300);
    assert.equal(sent.count(), 0, "nothing is sent");
    assert.equal(await values.locator(".turbo-answer").evaluate((a) => a.childElementCount), 0);
    // An edit, then the lesson's own.
    await boxes(values).fill("Fogg paid £2,000 for an elephant.");
    assert.equal(await resets(values).isVisible(), true);
    await run(values);
    assert.match(await note(values), /^1 mention in 34 bytes: 1 number, 1 amount of money, 0 quantities, 0 dates and 0 times\. No document date was selected\.$/);
    await resets(values).click();
    assert.equal(await boxes(values).inputValue(), TEXT);
    assert.equal(await resets(values).isVisible(), false);
    assert.equal(await status(values).textContent(), "Changed. Press Run.");
    assert.equal(await values.locator(".turbo-answer").evaluate((a) => a.childElementCount), 0, "the old answer goes");
    await run(values);
    assert.equal(await note(values), SUMMARY);
  });
});

test("a second Run while the first figure plays leaves one figure", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { values }) => {
    await run(values);
    assert.equal(await clockButton(values, "play").textContent(), "Pause");
    await press(values);
    await values.locator(".turbo-answer .turbo-clock").waitFor();
    await page.waitForTimeout(500);
    for (const part of [".vl-figure", ".vl-notice", "ol.vl-ledger", ".turbo-clock", ".vl-stamp", "table"]) {
      const want = part === "table" ? 2 : 1;
      assert.equal(await values.locator(`.turbo-answer ${part}`).count(), want, `${part} in the answer`);
    }
    assert.equal(await note(values), SUMMARY);
  });
});

test("at 1280 px none of the three tables is wider than its box", async () => {
  await onLesson({ width: 1280, height: 800, reducedMotion: "reduce" }, async (_page, { values, filters }) => {
    await run(values);
    await run(filters);
    for (const [name, table] of [
      ["mentions", mentionTable(values)],
      ["annotations", annotationTable(values)],
      ["filters", filters.locator("table.vc-table")],
    ] as [string, Locator][]) {
      const [wide, room] = await table.evaluate((t) => [Math.max(t.scrollWidth, t.getBoundingClientRect().width), (t.closest(".turbo-scroll") as HTMLElement).clientWidth]);
      assert.ok(wide <= room + 0.5, `the ${name} table is ${wide} px wide in a box of ${room} px`);
    }
  });
});

test("a long text keeps the mentions table under the same ceiling as the annotations table, with headings that stay", async () => {
  await onLesson({ width: 1280, height: 800, reducedMotion: "reduce" }, async (_page, { values }) => {
    await boxes(values).fill(Array.from({ length: 30 }, (_, k) => `Line ${k + 1} cost £${k + 2},000 for ${k + 3} km.`).join("\n"));
    await run(values);
    for (const box of [mentionBox(values), annotationBox(values)]) {
      const got = await box.evaluate((s) => ({ max: parseFloat(getComputedStyle(s).maxHeight), high: s.clientHeight, inner: s.scrollHeight, y: getComputedStyle(s).overflowY, sticky: getComputedStyle(s.querySelector("thead th") as Element).position }));
      assert.ok(Number.isFinite(got.max) && got.high <= got.max + 1, `the box is ${got.high} px under a ceiling of ${got.max} px`);
      assert.ok(got.inner > got.high && (got.y === "auto" || got.y === "scroll"), `the table (${got.inner} px) scrolls in its box (${got.high} px)`);
      assert.equal(got.sticky, "sticky", "the headings stay");
    }
  });
});

test("at 390 px the postmark stays inside the stage, DATE and all", async () => {
  await onLesson({ width: 390, height: 844, reducedMotion: "reduce" }, async (_page, { values }) => {
    await run(values);
    const got = await values.locator(".vl-stage").evaluate((stage) => {
      const s = stage.getBoundingClientRect();
      const stamp = (stage.querySelector(".vl-stamp") as Element).getBoundingClientRect();
      const words = (stage.querySelector(".vl-stamp-words") as Element).getBoundingClientRect();
      return { left: stamp.left - s.left, right: s.right - stamp.right, words: s.right - words.right, shown: stage.querySelector(".vl-stamp.on") !== null };
    });
    assert.equal(got.shown, true);
    assert.ok(got.left >= 0 && got.right >= 0, `the stamp is ${got.left} px in from the stage's left and ${got.right} px from its right`);
    assert.ok(got.words >= 0, `DOCUMENT DATE ends ${got.words} px inside the stage`);
  });
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px after both blocks ran the page does not scroll sideways, every control is in its block, each table scrolls in its own box, and the annotations table keeps under its ceiling (${colorScheme})`, async () => {
    await onLesson({ width: 390, height: 844, colorScheme, reducedMotion: "reduce" }, async (page, { values, filters }) => {
      await run(values);
      await run(filters);
      const [wide, window] = await widths(page);
      assert.ok(wide <= window, `the page is ${wide} px wide in a window of ${window} px`);
      assert.deepEqual(await outsideBlocks(page), []);
      for (const [block, table] of [
        [values, mentionTable(values)],
        [values, annotationTable(values)],
        [filters, filters.locator("table.vc-table")],
      ] as [Locator, Locator][]) {
        const box = await table.evaluate((t) => {
          const s = t.closest(".turbo-scroll") as HTMLElement | null;
          return s ? { left: s.getBoundingClientRect().left, right: s.getBoundingClientRect().right, fits: s.scrollWidth <= s.clientWidth + 1, scrolls: getComputedStyle(s).overflowX, own: s.querySelectorAll("table").length } : null;
        });
        if (!box) throw new Error("a table is not in a box that scrolls");
        const b = await block.boundingBox();
        if (!b) throw new Error("the block has no box");
        assert.equal(box.own, 1, "a box of its own");
        assert.ok(box.left >= b.x - 0.5 && box.right <= b.x + b.width + 0.5, "the table's box is inside its block");
        assert.ok(box.fits || box.scrolls === "auto" || box.scrolls === "scroll", "a wider table scrolls in its box");
      }
      // The annotations table is taller than its box may be, and scrolls inside it.
      const ceiling = await annotationBox(values).evaluate((s) => ({ max: parseFloat(getComputedStyle(s).maxHeight), high: s.clientHeight, inner: s.scrollHeight, y: getComputedStyle(s).overflowY }));
      assert.ok(Number.isFinite(ceiling.max) && ceiling.max > 0, `the annotations box has a ceiling: ${ceiling.max}`);
      assert.ok(ceiling.high <= ceiling.max + 1, `the annotations box is ${ceiling.high} px high under a ceiling of ${ceiling.max} px`);
      assert.ok(ceiling.inner > ceiling.high && (ceiling.y === "auto" || ceiling.y === "scroll"), `the annotations table (${ceiling.inner} px) scrolls inside its box (${ceiling.high} px)`);
      // A row of the annotations table is not taller than about five lines of its fields.
      const tallest = await annotationTable(values).evaluate((t) => {
        const line = parseFloat(getComputedStyle(t.querySelector("td.vl-fields code") as Element).lineHeight) || 18;
        return Math.max(...[...t.querySelectorAll("tbody tr")].map((r) => r.getBoundingClientRect().height)) / line;
      });
      assert.ok(tallest <= 5.6, `the tallest row is ${tallest.toFixed(2)} lines`);
      if (SHOTS) for (const [part, block] of [["values", values], ["filters", filters]] as [string, Locator][]) await block.screenshot({ path: `${SHOTS}/learn-values-${part}-phone-${colorScheme}.png` });
    });
  });
}

test("a row of the annotations table walked up to with the keys stops under the headings that stay, and not behind them", async () => {
  for (const view of [{ width: 1280, height: 900 }, { width: 390, height: 844 }]) {
    await onLesson({ ...view, reducedMotion: "reduce" }, async (page, { values }) => {
      await run(values);
      const table = annotationTable(values);
      const box = table.locator("xpath=ancestor::*[contains(concat(' ', normalize-space(@class), ' '), ' vl-scroll ')][1]");
      const count = await table.locator("tbody tr").count();
      // How many pixels of row k the headings cover.
      const covered = (k: number): Promise<number> =>
        table.evaluate((t, k) => {
          const head = t.querySelector("thead th")!.getBoundingClientRect();
          const row = t.querySelectorAll("tbody tr")[k].getBoundingClientRect();
          return Math.max(0, Math.round(head.bottom - row.top));
        }, k);
      assert.ok(await box.evaluate((b) => b.scrollHeight > b.clientHeight), `${view.width} px: the annotations table is taller than its box`);
      await box.focus();
      await page.keyboard.press("End");
      await page.keyboard.press("Home");
      assert.ok((await covered(0)) <= 1, `${view.width} px: Home shows the first row whole`);
      await page.keyboard.press("End");
      for (let k = count - 2; k >= 0; k--) {
        await page.keyboard.press("ArrowUp");
        assert.ok((await covered(k)) <= 1, `${view.width} px: row ${k + 1}, walked up to, is under the headings`);
      }
    });
  }
});
