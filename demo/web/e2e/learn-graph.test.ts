// The lesson "The document graph" in a real browser against the
// runner's own server (scripts/e2e-web.sh): the page, and the mechanics
// of its first block, `run graph`. The runner's tiny test models serve
// the profile default-v1, so the block runs here, but the numbers they
// give mean nothing: nothing here checks a number that depends on the
// model. learn-graph-later.test.ts holds the blocks `roundtrip` and
// `export`, and learn-graph-numbers.test.ts the lesson's numbers on the
// real model it names.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalyzePipelineRequestSchema, AnalyzeProgressiveEventSchema, type DocumentGraphResponse } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import {
  answers,
  boxes,
  calls,
  CLOCK,
  clockButton,
  counter,
  downloaded,
  envelopes,
  firstScreen,
  frameCount,
  htmlTable,
  lessonText,
  litRows,
  message,
  narration,
  narrations,
  offered,
  oneTableStop,
  open,
  openLesson,
  outsideBlocks,
  pictureLeft,
  pointed,
  pointedRow,
  press,
  resets,
  run,
  scrolled,
  seek,
  shownCall,
  status,
  tabOrder,
  ticked,
  walkTable,
  widths,
  type Find,
  type Opened,
} from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const PATH = "/learn/graph/document-graph";
const LESSON = lessonText(PATH);
const METHOD = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";
const GRAPH = LESSON.runs[0];
const LINES = GRAPH.lines.get("text") ?? [];
const MAX = GRAPH.lines.get("max-tokens")?.[0] ?? "";
const SAVE = GRAPH.lines.get("save")?.[0] ?? "";
/** The idle reading line of the score. */
const IDLE = "Point at an annotation to see what it refers to in the other layers.";
/** The frames: the text alone, one per layer, the finished score. */
const LAYERS = 9;
const FRAMES = 1 + LAYERS + 1;

interface Blocks {
  graph: Locator;
  roundtrip: Locator;
  export: Locator;
}

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onLesson(o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find: Find = await openLesson(page, BASE, PATH, 3);
    await body(page, { graph: find("graph"), roundtrip: find("roundtrip"), export: find("export") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const score = (graph: Locator): Locator => graph.locator(".sc-score");
const layersTable = (graph: Locator): Locator => graph.locator("table.sc-layers");
const itemsTable = (graph: Locator): Locator => graph.locator("table.sc-items");
const layersBox = (graph: Locator): Locator => graph.locator('div.turbo-scroll[aria-label="The layers, one per row"]');
const itemsBox = (graph: Locator): Locator => graph.locator("div.turbo-scroll:has(table.sc-items)");
/** The marks of lane `k` (counted from 0), in order. */
const marks = (graph: Locator, k: number): Locator => graph.locator(`.sc-track[data-lane="${k}"] .sc-mark`);
const lanes = (graph: Locator): Locator => graph.locator(".sc-lanes > .sc-row.sc-lane");
const laneButtons = (graph: Locator): Locator => graph.locator(".sc-label button.sc-name");
const line = async (graph: Locator): Promise<string> => (await pointed(graph).textContent()) ?? "";

/** The mark the score's keys hold, from its `aria-activedescendant`: its lane and place, or null at rest. */
async function held(graph: Locator): Promise<{ lane: number; i: number; label: string } | null> {
  const id = (await score(graph).getAttribute("aria-activedescendant")) ?? "";
  const m = /-(\d+)-(\d+)$/.exec(id);
  if (!m) return null;
  const label = (await graph.locator(`[id="${id}"]`).getAttribute("aria-label")) ?? "";
  return { lane: Number(m[1]), i: Number(m[2]), label };
}

/** The bytes `a to b` a reading of an item names. */
function spanOf(reading: string): [number, number] {
  const m = /bytes (\d+) to (\d+)/.exec(reading);
  if (!m) throw new Error(`no bytes in: ${reading}`);
  return [Number(m[1]), Number(m[2])];
}

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the document graph lesson opens with its three run blocks on, nothing missing, each with the lesson's caption before any Run, and no error (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, blocks) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "The document graph");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 3);
        assert.deepEqual(LESSON.runs.map((r) => r.name), ["graph", "roundtrip", "export"]);
        // The lesson needs an embedding model and the profile; the runner serves both, so nothing is missing.
        assert.match(LESSON.text, /^needs: task embed, profile default-v1$/m);
        assert.equal(await page.locator("li.lesson-need.unmet, ul.lesson-missing").count(), 0);
        for (const [k, block] of [blocks.graph, blocks.roundtrip, blocks.export].entries()) {
          assert.equal(await block.getAttribute("data-turbo-live"), "on");
          assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
          assert.equal(await block.locator(".turbo-off").count(), 0);
          assert.equal(await block.locator(".turbo-answer").evaluate((a) => a.childElementCount), 0, "nothing is drawn before Run");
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
          ["figures/graph-score.webp", "figures/graph-tape.webp", "figures/graph-export.webp"],
        );
        const [wide, high] = await widths(page);
        assert.ok(wide <= high, `the page is ${wide} px wide in a window ${high} px wide`);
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
    assert.equal(await blocks.count(), 3);
    for (let k = 0; k < 3; k++) {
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

for (const size of [{ width: 1280, height: 800 }, { width: 390, height: 844 }]) test(`the first Run button is on the first screen at ${size.width}`, async () => {
  await onLesson(size, async (page, { graph }) => {
    const at = await firstScreen(page, graph);
    assert.equal(at.scrollY, 0);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
  });
});

test("the first block's box holds the lesson's six paragraphs, one a line, and names no model, so the served ones are offered", async () => {
  assert.equal(LINES.length, 6);
  assert.equal(GRAPH.lines.get("model"), undefined);
  assert.deepEqual([MAX, SAVE], ["48", "journey.graph"]);
  LESSON.says("Each line of the box is one paragraph, and a line that starts with `#` is a heading.");
  await onLesson({ width: 1280, height: 900 }, async (_page, { graph }) => {
    assert.equal(await boxes(graph).count(), 1);
    assert.equal(await boxes(graph).inputValue(), LINES.join("\n"));
    assert.ok((await offered(graph)).length >= 2, "a Model menu with the served embedding models");
  });
});

test("Run with motion: the score opens on frame 1 of 11 and plays; Pause, Step, Back and the scrubber move it; the narration is a status that changes every frame", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { graph }) => {
    await press(graph);
    await graph.locator(".turbo-clock").waitFor();
    assert.equal(await counter(graph).textContent(), `Frame 1 of ${FRAMES}`);
    const play = clockButton(graph, "play");
    assert.equal(await play.isVisible(), true);
    assert.equal(await play.textContent(), "Pause", "it plays after Run");
    assert.match((await status(graph).textContent()) ?? "", /^Answered in \d+ ms, measured in this browser/);
    // It moves on by itself.
    assert.equal(await ticked(graph, `Frame 1 of ${FRAMES}`, 20_000), `Frame 2 of ${FRAMES}`);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    const stopped = (await counter(graph).textContent()) ?? "";
    await graph.page().waitForTimeout(4000);
    assert.equal(await counter(graph).textContent(), stopped, "Pause holds the frame");
    await seek(graph, 0);
    await clockButton(graph, "step").click();
    assert.equal(await counter(graph).textContent(), `Frame 2 of ${FRAMES}`);
    await clockButton(graph, "back").click();
    assert.equal(await counter(graph).textContent(), `Frame 1 of ${FRAMES}`);
    await seek(graph, FRAMES - 1);
    assert.equal(await counter(graph).textContent(), `Frame ${FRAMES} of ${FRAMES}`);
    // The narration: a status, never empty, never the same in two frames running.
    const said = await narrations(graph);
    assert.equal(said.length, FRAMES);
    said.forEach((s, i) => {
      assert.ok(s.length > 0, `frame ${i + 1} says something`);
      if (i) assert.notEqual(s, said[i - 1], `frames ${i} and ${i + 1} say different things`);
    });
  });
});

test("Run with reduced motion: the score opens on its last frame, still, with no Play; each frame shows the lanes that have come in; the first shows the text alone and the last all nine", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph }) => {
    await run(graph);
    assert.equal(await counter(graph).textContent(), `Frame ${FRAMES} of ${FRAMES}`);
    assert.equal(await clockButton(graph, "play").isVisible(), false);
    assert.equal(await frameCount(graph), FRAMES);
    await graph.page().waitForTimeout(3500);
    assert.equal(await counter(graph).textContent(), `Frame ${FRAMES} of ${FRAMES}`, "it does not play");
    const rows = await htmlTable(layersTable(graph));
    assert.equal(rows.length, LAYERS);
    for (let n = 0; n < FRAMES; n++) {
      await seek(graph, n);
      const shown = await lanes(graph).evaluateAll((rs) => rs.filter((r) => !(r as HTMLElement).hidden).length);
      const want = Math.min(n, LAYERS);
      assert.equal(shown, want, `frame ${n + 1} shows ${want} lanes`);
      assert.equal(await graph.locator(".sc-ruler-row").isVisible(), true, `the ruler is shown in every frame, the first too (frame ${n + 1})`);
      assert.equal(await graph.locator(".sc-ruler").evaluate((r) => r.getAnimations().length), 0, `with reduced motion the ruler does not move (frame ${n + 1})`);
      const said = ((await narration(graph).textContent()) ?? "").trim();
      if (n >= 1 && n <= LAYERS) {
        // A layer's frame names the step that wrote it and the layer, as the layers table has them.
        const [layer, writer] = rows[n - 1];
        assert.ok(said.startsWith(`The step ${writer} wrote the layer ${layer}: `), `frame ${n + 1}: ${said}`);
        assert.equal(await lanes(graph).nth(n - 1).evaluate((r) => r.classList.contains("adding")), true, `frame ${n + 1} adds lane ${n}`);
      }
    }
    await seek(graph, 0);
    assert.match(((await narration(graph).textContent()) ?? "").trim(), /^The text as it was sent: [\d,]+ bytes\. Every layer is a list of annotations on these bytes\.$/);
    await seek(graph, FRAMES - 1);
    assert.match(((await narration(graph).textContent()) ?? "").trim(), new RegExp(`^${LAYERS} layers over one text: [\\d,]+ annotations\\. ${IDLE.replaceAll(".", "\\.")}$`));
    // The text over the score is the six paragraphs.
    assert.deepEqual(await graph.locator(".sc-text p.sc-para").allTextContents(), LINES);
  });
});

test("the summary line, the layers table and the lanes agree: nine layers, annotations summed, the graph's size the download's", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph }) => {
    const got = answers(page, METHOD);
    await run(graph);
    const summary = await note(graph);
    const m = /^(\d+) layers over ([\d,]+) bytes of text: ([\d,]+) annotations\. The graph is ([\d,]+) bytes\.$/.exec(summary);
    if (!m) throw new Error(`the summary line: ${summary}`);
    const num = (s: string): number => Number(s.replaceAll(",", ""));
    assert.equal(Number(m[1]), LAYERS);
    assert.equal(num(m[2]), new TextEncoder().encode(LINES.join("\n\n")).length);
    const rows = await htmlTable(layersTable(graph));
    assert.deepEqual(await layersTable(graph).locator("thead th").allTextContents(), ["layer", "written by", "version", "model", "annotations", "made from"]);
    assert.equal(rows.reduce((s, r) => s + num(r[4]), 0), num(m[3]), "the annotations column adds up to the summary's count");
    // Each lane's label and its marks are its row's count.
    for (const [k, r] of rows.entries()) {
      assert.equal(await lanes(graph).nth(k).locator(".sc-count").textContent(), `${r[4]} annotations`, `lane ${k + 1}'s label`);
      assert.equal(await lanes(graph).nth(k).locator("button.sc-name code").textContent(), r[0]);
      assert.equal(await marks(graph, k).count(), num(r[4]), `lane ${k + 1} has a mark per item`);
      assert.equal(await lanes(graph).nth(k).locator(".sc-from").textContent(), `made from: ${r[5]}`, `lane ${k + 1} says what it was made from`);
    }
    // The graph in the answer is what the summary measures and what Save downloads.
    const events = envelopes(await got[0]).map((b) => fromBinary(AnalyzeProgressiveEventSchema, b));
    const complete = events.find((e) => e.event.case === "complete")?.event.value as DocumentGraphResponse;
    assert.equal(complete.graph.length, num(m[4]));
    const file = await downloaded(graph.locator(`button.sc-save`));
    assert.equal(await graph.locator("button.sc-save").textContent(), `Save ${SAVE}`);
    assert.equal(file.name, SAVE);
    assert.deepEqual(file.bytes, complete.graph);
    // The receipt's result_id is the SHA-256 of the graph's bytes, in lowercase hexadecimal.
    assert.equal(createHash("sha256").update(file.bytes).digest("hex"), complete.typed?.receipt?.result?.resultId);
    assert.deepEqual(complete.layers.map((l) => l.layer), rows.map((r) => r[0]));
  });
});

test("the figure's Tab stops: the score, then each lane's label, then the clock's Back and scrubber on the last frame; every lane's label chooses the lane the items table shows", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph }) => {
    await run(graph);
    const rows = await htmlTable(layersTable(graph));
    // On the last frame, where reduced motion opens it, Step has nowhere to go and is off.
    assert.equal(await clockButton(graph, "step").isDisabled(), true);
    const order = await tabOrder(page, graph.locator(".sc-figure"));
    const label = (await score(graph).getAttribute("aria-label")) ?? "";
    assert.match(label, /^9 layers and [\d,]+ annotations over the [\d,]+ bytes of the text, one row per layer\. Left and Right move along a row, Up and Down go to the row above or below, Home and End go to a row's first and last annotation, and Escape clears the choice\.$/);
    assert.equal(await score(graph).getAttribute("role"), "group");
    assert.deepEqual(order, [`div ${label}`, ...rows.map((r) => `button ${r[0]} ${r[4]} annotations`), "button Back", "input The layers: frame"]);
    // The items table shows the entities first; a label chooses its lane, by click or by key.
    const caption = (): Promise<string | null> => itemsTable(graph).locator("caption").textContent();
    assert.equal(await caption(), "The annotations of turbo:entities, one per row.");
    assert.equal(await laneButtons(graph).nth(4).getAttribute("aria-pressed"), "true");
    await laneButtons(graph).nth(2).click();
    assert.equal(await caption(), "The annotations of turbo:tokens, one per row.");
    assert.equal(await itemsTable(graph).locator("tbody tr").count(), Number(rows[2][4]));
    assert.deepEqual(await laneButtons(graph).evaluateAll((bs) => bs.map((b) => b.getAttribute("aria-pressed"))), rows.map((_, k) => String(k === 2)));
    await laneButtons(graph).nth(0).focus();
    await page.keyboard.press("Enter");
    assert.equal(await caption(), "The annotations of turbo:structure, one per row.");
    await laneButtons(graph).nth(1).focus();
    await page.keyboard.press("Space");
    assert.equal(await caption(), "The annotations of turbo:sentences, one per row.");
    assert.equal(await itemsBox(graph).getAttribute("aria-label"), "The annotations of turbo:sentences, one per row");
  });
});

test("the score's keys: Right, Left, Home and End walk a lane, Down and Up go to the lane below and above at the cursor's byte, Escape lets go, and the line reads the mark held", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph }) => {
    await run(graph);
    const rows = await htmlTable(layersTable(graph));
    await score(graph).focus();
    assert.equal(await line(graph), IDLE);
    assert.equal(await held(graph), null);
    const expect = async (key: string, lane: number, i: number): Promise<string> => {
      await page.keyboard.press(key);
      const h = await held(graph);
      assert.deepEqual([h?.lane, h?.i], [lane, i], `${key} holds mark ${i} of lane ${lane}`);
      assert.equal(await line(graph), h?.label, `${key}: the line reads the mark held`);
      assert.equal(await marks(graph, lane).nth(i).evaluate((m) => m.classList.contains("lit")), true, `${key}: the mark held is lit`);
      return h?.label ?? "";
    };
    // The first key holds the first mark of the first lane.
    await expect("ArrowRight", 0, 0);
    await expect("ArrowRight", 0, 1);
    await expect("ArrowLeft", 0, 0);
    await expect("End", 0, Number(rows[0][4]) - 1);
    await expect("Home", 0, 0);
    await expect("ArrowLeft", 0, 0);
    // Down, lane by lane: the item at the cursor's byte, or the nearest after it.
    for (let k = 1; k <= 4; k++) await expect("ArrowDown", k, 0);
    // The entities, mark by mark: the place names, whatever the model.
    const london = await expect("ArrowRight", 4, 1).then(() => expect("ArrowLeft", 4, 0));
    assert.ok(london.startsWith('Entity 0, "London", bytes 56 to 62: token 10 ("London"), in sentence 1'), london);
    for (let i = 1; i <= 5; i++) await expect("ArrowRight", 4, i);
    const hongKong = (await held(graph))?.label ?? "";
    assert.ok(hongKong.startsWith('Entity 5, "Hong Kong", bytes 283 to 292: tokens 53 and 54 ("Hong", "Kong"), in sentence 6'), hongKong);
    // Up from Hong Kong: the token at byte 283 is two lanes up, past the boundaries, whose ticks stand at a sentence's end.
    await page.keyboard.press("ArrowUp");
    const up = await held(graph);
    assert.equal(up?.lane, 3);
    assert.match(up?.label ?? "", /^Boundary \d+, after sentence \d+: a cut here costs \d+ \(\w+\)\.$/);
    await page.keyboard.press("ArrowUp");
    const token = await held(graph);
    assert.equal(token?.lane, 2);
    // Down from Hong Kong reaches the subwords at the same byte.
    await page.keyboard.press("ArrowDown");
    await page.keyboard.press("ArrowDown");
    assert.equal((await held(graph))?.lane, 4);
    await page.keyboard.press("ArrowDown");
    const sub = await held(graph);
    assert.equal(sub?.lane, 5);
    const [a, b] = spanOf(sub?.label ?? "");
    assert.ok(a <= 283 && 283 < b || a >= 283, `the subword under Hong Kong runs from ${a} to ${b}`);
    // The last lane, then Down stays there.
    for (let k = 6; k <= 8; k++) {
      await page.keyboard.press("ArrowDown");
      assert.equal((await held(graph))?.lane, k);
    }
    await page.keyboard.press("ArrowDown");
    assert.equal((await held(graph))?.lane, 8, "Down on the last lane stays there");
    assert.match((await held(graph))?.label ?? "", /^Vector \d+, \d+ numbers: the vector of chunk \d+\.$/);
    await page.keyboard.press("Escape");
    assert.equal(await held(graph), null, "Escape lets go");
    assert.equal(await line(graph), IDLE);
    assert.equal(await graph.locator(".sc-mark.lit").count(), 0);
    // Tab leaves the score for the first lane's label.
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("Tab");
    assert.equal(await laneButtons(graph).nth(0).evaluate((b) => b === document.activeElement), true);
    assert.equal(await line(graph), IDLE, "leaving the score lets go");
  });
});

test("pointing at a mark reads it and lights what it names; off the marks the line reads the column; every entity row reads what its mark reads, true of the table", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph }) => {
    await run(graph);
    const hk = marks(graph, 4).nth(5);
    await page.mouse.move(1, 1);
    await hk.hover();
    const reading = await line(graph);
    assert.equal(reading, await hk.getAttribute("aria-label"));
    assert.equal(await hk.evaluate((m) => m.classList.contains("lit")), true);
    // The tokens it is made of and their sentence are lit as named.
    const named = async (k: number): Promise<number[]> => marks(graph, k).evaluateAll((ms) => ms.flatMap((m, i) => (m.classList.contains("named") ? [i] : [])));
    assert.deepEqual(await named(2), [53, 54]);
    assert.deepEqual(await named(1), [6]);
    assert.equal((await named(6)).length, 1, "one chunk is named");
    assert.equal((await named(8)).length, 1, "and its vector");
    assert.ok((await graph.locator(".sc-links .sc-link").count()) >= 4, "a connector to each item named");
    // Marks one above the other are at the same place in the text: Hong Kong begins where token 53 begins and ends where token 54 ends.
    const [hkBox, t53, t54] = await Promise.all([hk.boundingBox(), marks(graph, 2).nth(53).boundingBox(), marks(graph, 2).nth(54).boundingBox()]);
    if (!hkBox || !t53 || !t54) throw new Error("a mark has no box");
    assert.ok(Math.abs(hkBox.x - t53.x) < 1, `Hong Kong starts at ${hkBox.x} px, token 53 at ${t53.x} px`);
    assert.ok(Math.abs(hkBox.x + hkBox.width - (t54.x + t54.width)) < 1, `Hong Kong ends at ${hkBox.x + hkBox.width} px, token 54 at ${t54.x + t54.width} px`);
    // The row of the items table for that entity is lit.
    assert.deepEqual(await litRows(itemsTable(graph).locator("tbody tr")), [5]);
    // Off the marks, in the entities' lane before the first place name: the column at that byte.
    const box = await graph.locator('.sc-track[data-lane="4"]').boundingBox();
    if (!box) throw new Error("the entities' lane has no box");
    await page.mouse.move(box.x + box.width * 0.05, box.y + box.height / 2);
    const column = await line(graph);
    assert.match(column, /^Byte \d+: block \d+ \((section|heading|paragraph)\), sentence 0, /);
    assert.equal(await graph.locator(".sc-cursor-num").isVisible(), true, "the cursor's byte is on the ruler");
    assert.equal(await graph.locator(".sc-cursor-num").textContent(), /^Byte (\d+)/.exec(column)?.[1]);
    await page.mouse.move(1, 1);
    assert.equal(await line(graph), IDLE, "the line goes back when the pointer leaves");
    // Every entity row of the items table reads its mark, and the reading is true of the row.
    const rows = itemsTable(graph).locator("tbody tr");
    const table = await htmlTable(itemsTable(graph));
    assert.deepEqual(await itemsTable(graph).locator("thead th").allTextContents(), ["#", "bytes", "text", "refers to", "details"]);
    for (const [k, [i, bytes, text, names, holds]] of table.entries()) {
      assert.equal(holds, "a location", `entity row ${k + 1} holds its kind`);
      const said = await pointedRow(page, rows, k, pointed(graph));
      assert.equal(said, await marks(graph, 4).nth(k).getAttribute("aria-label"), `entity row ${k + 1} reads its mark`);
      assert.ok(said.startsWith(`Entity ${i}, "${text}", bytes ${bytes.replace("..", " to ")}: `), `entity row ${k + 1}: ${said}`);
      const [tokens, sentence] = names.split(", ");
      assert.ok(said.includes(`: ${tokens} (`), `entity row ${k + 1} names ${tokens}: ${said}`);
      assert.ok(said.includes(`, in ${sentence}`), `entity row ${k + 1} names ${sentence}: ${said}`);
      const [a, b] = bytes.split("..").map(Number);
      assert.equal(new TextDecoder().decode(new TextEncoder().encode(LINES.join("\n\n")).subarray(a, b)), text, `entity ${i} is the bytes ${bytes} of the text`);
    }
    await page.mouse.move(1, 1);
    // A token row, once the tokens are chosen, reads the token's mark.
    await laneButtons(graph).nth(2).click();
    assert.equal(await pointedRow(page, itemsTable(graph).locator("tbody tr"), 10, pointed(graph)), await marks(graph, 2).nth(10).getAttribute("aria-label"));
    await page.mouse.move(1, 1);
  });
});

test("the layers table and the items table are each one Tab stop whose arrow keys walk their rows as pointing does", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph }) => {
    await run(graph);
    const rows = await htmlTable(layersTable(graph));
    await oneTableStop(page, layersBox(graph), "layers");
    await walkTable(page, layersBox(graph), layersTable(graph).locator("tbody tr"), pointed(graph), "layers");
    // Pointing at a layer's row reads its frame's sentences and lights its lane.
    const said = await narrations(graph);
    for (const k of [0, 4, 8]) {
      assert.equal(await pointedRow(page, layersTable(graph).locator("tbody tr"), k, pointed(graph)), said[k + 1], `the row of ${rows[k][0]} reads what its frame says`);
      assert.equal(await graph.locator(".sc-track.lit").evaluateAll((ts) => ts.map((t) => (t as HTMLElement).dataset.lane)).then((l) => l.join()), String(k));
    }
    await page.mouse.move(1, 1);
    await oneTableStop(page, itemsBox(graph), "items");
    await walkTable(page, itemsBox(graph), itemsTable(graph).locator("tbody tr"), pointed(graph), "items");
    await pictureLeft(page, graph.locator(".sc-lanes"), itemsBox(graph), itemsTable(graph).locator("tbody tr"), pointed(graph), "items");
    assert.equal(await line(graph), IDLE);
  });
});

test("Show the call lists the method and the request the lesson describes, and the request sent holds the text, the profile, the budget of 48 and the model", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph }) => {
    const model = (await offered(graph))[0];
    const call = await shownCall(graph);
    assert.match((await graph.locator(".turbo-call-body p code").first().textContent()) ?? "", /AnalysisService\/AnalyzeDocumentProgressive$/);
    assert.equal(call.get("doc_id"), '"lesson"');
    assert.equal(call.get("profile"), '"default-v1"');
    LESSON.says("The call ran `default-v1`, a ready-made pipeline of nine steps.");
    assert.equal(call.get("chunk_budget"), `{max_tokens: ${MAX}}`);
    LESSON.says(`The block asked for chunks of at most ${MAX} of the model's tokens, `);
    assert.equal(call.get("model"), `"${model}"`);
    assert.ok((call.get("text") ?? "").startsWith(`"${LINES[0]}\n\n${LINES[1].slice(0, 20)}`), call.get("text"));
    assert.notEqual(call.get("typed_result"), "not set");
    const sent = calls(page, METHOD);
    await run(graph);
    assert.equal(sent.count(), 1);
    const request = fromBinary(AnalyzePipelineRequestSchema, message(sent.bodies[0], true));
    assert.equal(request.docId, "lesson");
    assert.equal(request.text, LINES.join("\n\n"), "the paragraphs joined by an empty line");
    assert.equal(request.profile, "default-v1");
    assert.equal(request.chunkBudget?.maxTokens, Number(MAX));
    assert.equal(request.model, model);
    assert.equal(request.typedResult?.view, 0);
    assert.equal(request.typedResult?.offsets ?? OffsetMode.UTF8, OffsetMode.UTF8);
  });
});

test("an empty box turns Run off, says why and sends nothing; the lesson's own brings the text back; a second Run while the first plays leaves one figure", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { graph }) => {
    const sent = calls(page, METHOD);
    const box = boxes(graph);
    await box.fill("");
    assert.equal(await graph.locator("button.turbo-run").isDisabled(), true);
    assert.equal(await status(graph).textContent(), "Write at least one line to run.");
    await box.fill("  \n  ");
    assert.equal(await graph.locator("button.turbo-run").isDisabled(), true, "a box of spaces is empty");
    await box.press("Control+Enter");
    assert.equal(sent.count(), 0, "nothing is sent");
    assert.equal(await resets(graph).isVisible(), true);
    await resets(graph).click();
    assert.equal(await box.inputValue(), LINES.join("\n"));
    assert.equal(await resets(graph).isVisible(), false);
    assert.equal(await graph.locator("button.turbo-run").isDisabled(), false);
    // An edit, then the lesson's own again.
    await box.fill(LINES.slice(0, 2).join("\n"));
    assert.equal(await status(graph).textContent(), "Changed. Press Run.");
    await resets(graph).click();
    assert.equal(await box.inputValue(), LINES.join("\n"));
    // Two runs, the second while the first plays: one figure.
    await press(graph);
    assert.equal(await clockButton(graph, "play").textContent(), "Pause");
    await press(graph);
    assert.equal(sent.count(), 2);
    assert.equal(await graph.locator(".sc-figure").count(), 1);
    assert.equal(await graph.locator(".sc-score").count(), 1);
    assert.equal(await counter(graph).textContent(), `Frame 1 of ${FRAMES}`, "the second figure starts again");
    await clockButton(graph, "play").click();
  });
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px after all three blocks ran (${colorScheme}): no sideways scroll, every control inside its block, each table in its own scroll box`, async () => {
    await onLesson({ width: 390, height: 844, colorScheme, reducedMotion: "reduce" }, async (page, { graph, roundtrip, export: exp }) => {
      await run(graph);
      await run(roundtrip);
      await run(exp, ".fc-card");
      const [wide, high] = await widths(page);
      assert.ok(wide <= high, `the page is ${wide} px wide in a window ${high} px wide`);
      assert.deepEqual(await outsideBlocks(page), []);
      // Each table is inside a scroll box of its own.
      const loose = await page.locator("figure.turbo-block .turbo-answer table").evaluateAll((ts) => ts.filter((t) => !t.parentElement?.matches(".turbo-scroll")).map((t) => t.className));
      assert.deepEqual(loose, []);
      assert.ok((await page.locator("figure.turbo-block .turbo-answer table").count()) >= 5, "the layers, items, parts, file and formats tables");
      // On a narrow page the lane's label stands above its lane.
      const [label, track] = await Promise.all([lanes(graph).nth(0).locator(".sc-label").boundingBox(), lanes(graph).nth(0).locator(".sc-track").boundingBox()]);
      assert.ok(label && track && label.y + label.height <= track.y + 0.5, "the label is above the lane");
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/learn-graph-390-${colorScheme}.png`, fullPage: true });
    });
  });
}

/** Where the bent line stands, in px from the top of the lanes box: its trunk (top and height), its arrowhead and its stubs. */
interface Bend {
  trunk: [number, number][];
  into: number[];
  stubs: number[];
}

function bendOf(graph: Locator): Promise<Bend> {
  return graph.evaluate((fig) => {
    const box = fig.querySelector(".sc-lanes")!.getBoundingClientRect();
    const y = (e: Element): number => e.getBoundingClientRect().top - box.top;
    return {
      trunk: [...fig.querySelectorAll(".sc-trunk")].map((e) => [y(e), e.getBoundingClientRect().height] as [number, number]),
      into: [...fig.querySelectorAll(".sc-into")].map(y),
      stubs: [...fig.querySelectorAll(".sc-stub:not(.sc-into)")].map(y),
    };
  });
}

/** Waits until nothing in the score moves: no transition or animation runs and every lane's marks are drawn. */
async function atRest(graph: Locator): Promise<void> {
  await graph.page().waitForFunction((s) => (s as Element).getAnimations({ subtree: true }).length === 0 && [...(s as Element).querySelectorAll<HTMLElement>(".sc-ink")].every((i) => i.style.clipPath === ""), await score(graph).elementHandle());
}

function sameBend(played: Bend, still: Bend, what: string): void {
  const flat = (b: Bend): number[] => [...b.trunk.flat(), ...b.into, ...b.stubs];
  assert.deepEqual([played.trunk.length, played.into.length, played.stubs.length], [still.trunk.length, still.into.length, still.stubs.length], `${what}: ${JSON.stringify(played)} against ${JSON.stringify(still)}`);
  const [a, b] = [flat(played), flat(still)];
  a.forEach((v, k) => assert.ok(Math.abs(v - b[k]) <= 1, `${what}: ${JSON.stringify(played)} against ${JSON.stringify(still)}`));
}

for (const width of [1280, 720]) {
  test(`at ${width} px the bent "made from" line of a frame reached by playing comes to rest where the same frame reached with the slider has it, frames 3 to 10`, async () => {
    await onLesson({ width, height: 900 }, async (page, { graph }) => {
      await press(graph);
      await graph.locator(".turbo-clock").waitFor();
      assert.equal(await clockButton(graph, "play").textContent(), "Pause", "it plays from frame 1");
      const played = new Map<number, Bend>();
      const handle = await counter(graph).elementHandle();
      for (let n = 3; n <= 10; n++) {
        await page.waitForFunction(([c, w]) => (c as Element).textContent === w, [handle, `Frame ${n} of ${FRAMES}`] as const, { timeout: 30_000 });
        await atRest(graph);
        assert.equal(await counter(graph).textContent(), `Frame ${n} of ${FRAMES}`, `frame ${n} came to rest before the next`);
        played.set(n, await bendOf(graph));
        if (SHOTS && n === 8) await score(graph).screenshot({ path: `${SHOTS}/learn-graph-bend-played-${width}.png` });
      }
      await clockButton(graph, "play").click();
      for (let n = 3; n <= 10; n++) {
        await seek(graph, n - 1);
        await atRest(graph);
        const still = await bendOf(graph);
        assert.equal(still.into.length, 1, `frame ${n} has its arrowhead`);
        sameBend(played.get(n)!, still, `frame ${n}, played and then reached with the slider`);
      }
    });
  });
}

test("the first frame holds the ruler of the text's bytes, which draws in from left to right with motion allowed, and the box is never empty", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { graph }) => {
    // What moves on the ruler is noted at every screen refresh from before Run, so a test that reads it later still knows.
    await page.evaluate(() => {
      const look = (): void => {
        const ruler = document.querySelector('figure.turbo-block[data-turbo-name="graph"] .sc-ruler');
        const moving = ruler?.getAnimations().filter((a) => a.playState === "running").map((a) => `${ruler.className} ${(a as CSSAnimation).animationName}`);
        if (moving?.length) document.documentElement.setAttribute("data-e2e-moved", moving.join());
        else requestAnimationFrame(look);
      };
      requestAnimationFrame(look);
    });
    await press(graph);
    await graph.locator(".turbo-clock").waitFor();
    assert.equal(await counter(graph).textContent(), `Frame 1 of ${FRAMES}`);
    assert.equal(await graph.locator(".sc-ruler-row").isVisible(), true, "the ruler is there in frame 1");
    const bytes = String(new TextEncoder().encode(LINES.join("\n\n")).length);
    assert.equal(await graph.locator(".sc-ruler .sc-tick.sc-end .sc-num").textContent(), bytes, "its last tick is the text's length");
    assert.equal(await graph.locator(".sc-ruler .sc-tick .sc-num").first().textContent(), "0");
    assert.equal(await page.locator("html").getAttribute("data-e2e-moved"), "sc-ruler sc-drawing sc-draw-in", "the ruler draws in");
    const ms = await graph.locator(".sc-ruler").evaluate((r) => parseFloat(getComputedStyle(r).animationDuration) * 1000);
    assert.ok(ms > 0 && ms < 1000, `the ruler draws in in under a second: ${ms} ms`);
    if (SHOTS) {
      await page.waitForTimeout(300);
      await score(graph).screenshot({ path: `${SHOTS}/learn-graph-frame1-mid.png` });
    }
    assert.equal(await lanes(graph).evaluateAll((rs) => rs.filter((r) => !(r as HTMLElement).hidden).length), 0, "frame 1 has no lane yet");
    await clockButton(graph, "play").click();
  });
});

test("on a touch screen at 390 px a tap on a mark holds its reading after the finger lifts, a finger's width off a mark still takes it, a tap on a row of the items table holds that row's, and a tap on empty picture lets go", async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, reducedMotion: "reduce" });
    const page = await context.newPage();
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(`page error: ${e.message}`));
    const graph = (await openLesson(page, BASE, PATH, 3))("graph");
    // Run is tapped too: on a phone there is no mouse to rest anywhere.
    await graph.locator("button.turbo-run").tap();
    await graph.locator(CLOCK).waitFor();
    await scrolled(page);
    // In the middle of the window, clear of the page's bar at its top.
    const centre = (l: Locator): Promise<void> => l.evaluate((e) => e.scrollIntoView({ block: "center" }));
    const tap = async (x: number, y: number): Promise<void> => {
      await page.touchscreen.tap(x, y);
      await page.waitForTimeout(100);
    };
    LESSON.says("Point at `Hong Kong` in the row `turbo:entities`.");
    const hk = marks(graph, 4).nth(5);
    await centre(hk);
    const box = await hk.boundingBox();
    if (!box) throw new Error("Hong Kong's mark has no box");
    await tap(box.x + box.width / 2, box.y + box.height / 2);
    const reading = await line(graph);
    assert.ok(reading.startsWith('Entity 5, "Hong Kong", bytes 283 to 292: tokens 53 and 54 ("Hong", "Kong"), in sentence 6'), reading);
    assert.equal(reading, await hk.getAttribute("aria-label"));
    await page.waitForTimeout(1000);
    assert.equal(await line(graph), reading, "the reading is still there a second after the finger lifted");
    assert.equal(await hk.evaluate((m) => m.classList.contains("lit")), true, "and the mark is still lit");
    assert.deepEqual(await litRows(itemsTable(graph).locator("tbody tr")), [5], "and its row");
    // A finger is wider than a mark: 10 px left of London's mark, where no other mark is, takes London.
    const london = await marks(graph, 4).nth(0).boundingBox();
    if (!london) throw new Error("London's mark has no box");
    await tap(london.x - 10, london.y + london.height / 2);
    assert.equal(await line(graph), await marks(graph, 4).nth(0).getAttribute("aria-label"), "a tap 10 px off London's mark takes it");
    // A piece of a word in no word, the first # of the heading at byte 233: a tap reads it by its own bytes, and the label of
    // its lane just above it, which the browser may give the tap's click, does not change the items table.
    const hash = graph.locator('.sc-track[data-lane="5"] .sc-mark[aria-label*=", bytes 233 to "]');
    assert.equal(await hash.count(), 1, "one subword starts at byte 233");
    const hb = await hash.boundingBox();
    if (!hb) throw new Error("the subword has no box");
    await tap(hb.x + hb.width / 2, hb.y + hb.height / 2);
    assert.match(await line(graph), /^Subword \d+, "#", bytes 233 to 234: in no word, in sentence 5, /);
    assert.equal(await itemsTable(graph).locator("caption").textContent(), "The annotations of turbo:entities, one per row.", "the tap chose no lane");
    // A tap on a row of the items table holds that row's reading.
    const row = itemsTable(graph).locator("tbody tr").nth(2);
    await centre(row);
    const rb = await row.boundingBox();
    if (!rb) throw new Error("the row has no box");
    await tap(rb.x + Math.min(rb.width / 2, 60), rb.y + rb.height / 2);
    const rowReading = await marks(graph, 4).nth(2).getAttribute("aria-label");
    assert.equal(await line(graph), rowReading, "a tap on row 3 reads entity 2");
    await page.waitForTimeout(1000);
    assert.equal(await line(graph), rowReading, "and still does a second later");
    assert.deepEqual(await litRows(itemsTable(graph).locator("tbody tr")), [2]);
    if (SHOTS) await page.screenshot({ path: `${SHOTS}/learn-graph-390-held.png` });
    // A tap in the picture far from every mark lets go.
    const lane = graph.locator('.sc-track[data-lane="4"]');
    await centre(lane);
    const [t, first] = await Promise.all([lane.boundingBox(), marks(graph, 4).nth(0).boundingBox()]);
    if (!t || !first) throw new Error("the entities' lane has no box");
    assert.ok(first.x - t.x > 16 + 4, "London's mark stands more than a finger's width from the lane's start");
    await tap(t.x + 2, t.y + t.height / 2);
    assert.equal(await line(graph), IDLE, "a tap away from every mark lets go");
    assert.equal(await graph.locator(".sc-mark.lit").count(), 0);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("the column details: clicking the name turbo:chunks lists the chunks, and each chunk's cell is the tokens its reading names; at 1280 px the items table is no wider than its box", async () => {
  LESSON.says("To see these numbers, click the name `turbo:chunks` at the left of its row. The table at the bottom of the block then lists the four chunks, and its column **details** has the tokens of each.");
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph }) => {
    await run(graph);
    const real = (await offered(graph)).includes("potion-base-8M") && (await graph.locator("select").inputValue()) === "potion-base-8M";
    const rows = await htmlTable(layersTable(graph));
    const C = rows.findIndex((r) => r[0] === "turbo:chunks");
    await laneButtons(graph).nth(C).click();
    assert.equal(await itemsTable(graph).locator("caption").textContent(), "The annotations of turbo:chunks, one per row.");
    const table = await htmlTable(itemsTable(graph));
    const holds = table.map((r) => r[4]);
    for (const [k, h] of holds.entries()) {
      assert.match(h, /^[\d,]+ tokens? of the model(, over the budget)?$/, `chunk ${k}`);
      assert.ok(((await marks(graph, C).nth(k).getAttribute("aria-label")) ?? "").includes(`: ${table[k][3].split(", chunk")[0]}, ${h}`), `chunk ${k}'s reading says ${h}`);
    }
    // On the lesson's own model, the cells are the lesson's numbers.
    if (real) assert.deepEqual(holds, ["87 tokens of the model, over the budget", "27 tokens of the model", "30 tokens of the model", "30 tokens of the model"]);
    if (SHOTS) await itemsBox(graph).screenshot({ path: `${SHOTS}/learn-graph-chunks-table.png` });
    // No table is wider than its box, for any lane, at this width.
    for (let k = 0; k < rows.length; k++) {
      await laneButtons(graph).nth(k).click();
      const [wide, room] = await itemsBox(graph).evaluate((b) => [b.scrollWidth, b.clientWidth]);
      assert.ok(wide <= room, `the items of ${rows[k][0]} are ${wide} px wide in a box of ${room} px`);
    }
    const [wide, room] = await layersBox(graph).evaluate((b) => [b.scrollWidth, b.clientWidth]);
    assert.ok(wide <= room, `the layers table is ${wide} px wide in a box of ${room} px`);
  });
});

test("each layer's frame says what an item of it is in the words of the lesson's table, and the step that wrote it", async () => {
  const table = LESSON.table("Nine layers over one text");
  assert.equal(table.length, LAYERS);
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph }) => {
    await run(graph);
    const said = await narrations(graph);
    for (const [k, [layer, writer, , what]] of table.entries()) {
      const [l, w] = [layer.replaceAll("`", ""), writer.replaceAll("`", "")];
      const frame = said[k + 1];
      assert.ok(frame.startsWith(`The step ${w} wrote the layer ${l}: `), frame);
      // The vectors' width is the model's: the tiny test model's is not 256.
      const words = l.startsWith("turbo:embeddings") ? /, each a vector of [\d,]+ numbers\. / : `, each ${what}. `;
      if (typeof words === "string") assert.ok(frame.includes(words), `the frame of ${l} says "${words}": ${frame}`);
      else assert.match(frame, words);
    }
  });
});

test("a text with people in it: the frame of the names and their row of the layers table say how many are read as places, and the column details has the score of the doubtful ones", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph }) => {
    await boxes(graph).fill("Alice was beginning to get very tired of reading. Mary Ann left Paris.");
    await run(graph);
    const layers = await htmlTable(layersTable(graph));
    const E = layers.findIndex((r) => r[0] === "turbo:entities");
    const frame = (await narrations(graph))[E + 1];
    assert.ok(frame.startsWith("The step turbo-geo:names wrote the layer turbo:entities: 3 annotations, each a name, 1 of them read as a place. "), frame);
    assert.equal(await pointedRow(page, layersTable(graph).locator("tbody tr"), E, pointed(graph)), frame);
    assert.deepEqual((await htmlTable(itemsTable(graph))).map((r) => [r[1], r[2], r[4]]), [
      ["0..5", "Alice", "a location, with a score of only 0.15"],
      ["50..54", "Mary", "a location, with a score of only 0.15"],
      ["64..69", "Paris", "a location"],
    ]);
    const [wide, room] = await itemsBox(graph).evaluate((b) => [b.scrollWidth, b.clientWidth]);
    assert.ok(wide <= room, `the items table is ${wide} px wide in a box of ${room} px`);
  });
});

test("the box of the text has its label as its name, the Model menu is named Model, and the slider's value text is the counter's words at the first, a middle and the last frame", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph }) => {
    const settings = graph.locator(".turbo-lines");
    assert.ok((await settings.count()) >= 1);
    for (let k = 0; k < (await settings.count()); k++) {
      const label = ((await settings.nth(k).locator("label").textContent()) ?? "").trim();
      const box = settings.nth(k).locator("textarea, input");
      const named = graph.getByRole("textbox", { name: label, exact: true });
      assert.equal(await named.count(), 1, `one box is named "${label}"`);
      assert.equal(await named.evaluate((n, b) => n === b, await box.elementHandle()), true, `the box beside "${label}" is the one named so`);
    }
    if (await graph.locator("select").count()) assert.equal(await graph.getByRole("combobox", { name: "Model", exact: true }).count(), 1, "the menu is named Model");
    LESSON.says("If a **Model** menu appears, choose `potion-base-8M` to follow the numbers in this lesson.");
    await run(graph);
    for (const n of [0, 5, FRAMES - 1]) {
      await seek(graph, n);
      assert.equal(await graph.locator(".turbo-clock input[type=range]").getAttribute("aria-valuetext"), await counter(graph).textContent(), `frame ${n + 1}`);
    }
  });
});
