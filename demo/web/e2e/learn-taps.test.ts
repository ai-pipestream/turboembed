// On a phone a tap reads what a mouse reads at the same place, the
// reading stays when the finger lifts, and its words are on the screen
// (docs/manual.md, "The rules every block keeps"). This holds in every run
// block of every lesson, in its pictures and in its tables. The lessons
// come from manual/SUMMARY.md and the tests name no figure: at marks
// spread over each picture, and at the first, the middle and the last row
// of each table, they read what a mouse on it reads and then tap the same
// point. The server is one of their own with the two models the lessons
// are written about, one of them a second time in int8, and a small test
// model for the blocks that draw lemmas and dependency trees. What it
// answers means nothing, but a tap reads it all the same. The lesson on
// trees gets the ones of its own parser in these answers (trees-page.ts),
// since a table of who did what needs a tree that means something. The
// same pages show that a picture's buttons are next to its sentence.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { readFileSync } from "node:fs";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { choose, open, openLesson, press, run, scrolled } from "./lesson-page.js";
import { Stack } from "./stack.js";
import { PATH as TREES, withTrees } from "./trees-page.js";
import { DETECTIVE, MASTS, OLD, STORY, TELESCOPE } from "../test/treefixture.js";

const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`, `name=potion-base-8M-fast,bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=1,precision=PRECISION_FASTEST`, `bundle=${BUNDLES}/potion-multilingual-128M,device=${DEVICE},sessions=2`, `bundle=testdata/tiny-bert-heads-bundle,device=${DEVICE},sessions=1`];
MODELS.push(`bundle=${BUNDLES}/snowflake-arctic-embed-m-v1.5,device=cpu,sessions=1`);
MODELS.push(`bundle=${BUNDLES}/all-minilm-l6-v2,device=cpu,sessions=1`);
const PHONE = { width: 390, height: 844, touch: true, reducedMotion: "reduce" } as const;

/** The lessons that are written, as manual/SUMMARY.md lists them. */
const LESSONS = [...new TextDecoder().decode(readFileSync("manual/SUMMARY.md")).matchAll(/\]\(([^)]+)\.md\)/g)].map((m) => m[1]);
/** The lessons this server cannot answer: "Loading models" needs a catalog, and its own tests tap it (learn-models-clicks.test.ts). */
// Only learn-answers.test.ts supplies the local reranker and answer model.
// The catalog has its own admin listener and tab handoff check.
// The training test taps its live stream on a separate admin server.
// Clients prints one line, with no table or picture. Its test taps Run.
const ELSEWHERE = ["integration/clients", "models/train-static", "models/bundles-zoo-licences", "start/loading-models", "retrieval/rerank-and-answers"];

/** How many marks of a block's pictures are tapped. */
const TAPS = 6;
/** The reading line of a figure. */
const LINE = ".turbo-pointed:not([aria-hidden]), .tk-reads";

/** The parts of an answer that a reader may point at, marked in the page by number. The marks come first, in an order that jumps about the pictures. */
function parts(answer: Locator): Promise<{ marks: number; rows: number }> {
  return answer.evaluate((a, line) => {
    const shown = (e: Element): boolean => {
      const b = e.getBoundingClientRect();
      return e.checkVisibility() && b.width + b.height > 1;
    };
    for (const old of a.querySelectorAll("[data-e2e-part]")) old.removeAttribute("data-e2e-part");
    const drawn = [...a.querySelectorAll(".turbo-stage *")].filter((e) => e.childElementCount === 0 && !e.closest(`button, input, a, table, .turbo-clock, .turbo-legend, .turbo-says, ${line}`) && shown(e));
    const jump = 0.618 * drawn.length;
    const marks = [...new Set(drawn.map((_, i) => drawn[Math.floor(i * jump) % drawn.length]))].slice(0, 60);
    const rows = [...a.querySelectorAll("table")].flatMap((t) => {
      const all = [...t.querySelectorAll("tr")].filter((r) => r.querySelector("td") && shown(r));
      return [...new Set([all[0], all[all.length >> 1], all[all.length - 1]])].filter(Boolean);
    });
    [...marks, ...rows].forEach((e, i) => e.setAttribute("data-e2e-part", String(i)));
    return { marks: marks.length, rows: rows.length };
  }, LINE);
}

/** What the reading line of an answer says now. */
function reads(answer: Locator): Promise<string> {
  return answer.evaluate((a, line) => [...a.querySelectorAll(line)].map((e) => (e.textContent ?? "").replace(/\s+/g, " ").trim()).join(" / "), LINE);
}

/** Brings part `i` into the window and gives the point at its middle, or null when the part has gone or a pointer there is not on it, or for a mark not on the picture. */
function middle(answer: Locator, i: number): Promise<[number, number] | null> {
  return answer.evaluate((a, n) => {
    const e = a.querySelector(`[data-e2e-part="${n}"]`);
    if (!e) return null;
    const at = (): [number, number] => {
      const b = e.getBoundingClientRect();
      return [(Math.max(b.left, 0) + Math.min(b.right, innerWidth)) / 2, b.top + b.height / 2];
    };
    // A row may be scrolled out of the table's own box, and a mark out of its picture's.
    const on = e.tagName === "TR" ? e : (e.closest("svg, canvas") ?? e.closest(".turbo-stage") ?? e);
    const seen = ([x, y]: [number, number]): boolean => y > 80 && y < innerHeight - 20 && on.contains(document.elementFromPoint(x, y));
    if (!seen(at())) e.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
    return seen(at()) ? at() : null;
  }, i);
}

interface Bar {
  text: string;
  top: number;
  bottom: number;
}

/** The bar at the edge of the window, when it shows. */
function bar(page: Page): Promise<Bar | null> {
  return page.evaluate(() => {
    const b = document.querySelector(".turbo-readbar.on");
    const { top, bottom } = b?.getBoundingClientRect() ?? { top: 0, bottom: 0 };
    return b && { text: (b.textContent ?? "").replace(/\s+/g, " ").trim(), top, bottom };
  });
}

/** Holds that the reading line of `answer` is in the window, or the bar with the same words, clear of `y`, where the reader looks. */
async function inSight(page: Page, answer: Locator, y: number | null, what: string): Promise<void> {
  const seen = await answer.locator(LINE).first().evaluate((l) => l.getBoundingClientRect().top >= 0 && l.getBoundingClientRect().bottom <= innerHeight);
  const b = await bar(page);
  assert.equal(b === null, seen, `${what}: the bar shows when the figure's own line is out of sight, and only then`);
  if (!b) return;
  assert.equal(b.text, await reads(answer), `${what}: the bar has the words of the line`);
  assert.ok(b.top >= 0 && b.bottom <= (page.viewportSize()?.height ?? 0), `${what}: the bar, from ${b.top} to ${b.bottom} px, is in the window`);
  assert.ok(y === null || y < b.top || y > b.bottom, `${what}: the bar, from ${b.top} to ${b.bottom} px, covers the place at ${y} px`);
}

/** What a mouse on part `i` reads and where it then is, or null when the part cannot be pointed at. The first long reading moves the parts under the line: the mouse follows its part. */
async function pointed(page: Page, answer: Locator, i: number): Promise<{ at: [number, number]; want: string } | null> {
  let at: [number, number] | null = null;
  for (let tries = 0; tries < 4; tries++) {
    const now = await middle(answer, i);
    // A picture may draw itself again for the part pointed at, which then has another element.
    if (!now || (at && Math.abs(now[0] - at[0]) + Math.abs(now[1] - at[1]) < 2)) break;
    at = now;
    await page.mouse.move(...at);
    await page.waitForTimeout(40);
  }
  return at && { at, want: await reads(answer) };
}

/**
 * What a mouse reads within a finger's width of `at`, where it reads
 * `want`: a finger on several narrow parts reads one of them. None when
 * `at` is within a pixel of the part's edge, which no reader aims at.
 */
async function underFinger(page: Page, answer: Locator, at: [number, number], want: string, idle: string): Promise<Set<string>> {
  const near = new Set([want]);
  for (const dx of [-1, 1, -9, -5, 5, 9]) {
    await page.mouse.move(at[0] + dx, at[1]);
    const beside = await reads(answer);
    if (Math.abs(dx) === 1 && beside !== want) return new Set();
    near.add(beside);
  }
  near.delete(idle);
  return near;
}

/** Taps the parts of a drawn answer that read something under a mouse, and holds each reading to the mouse's. Gives how many it tapped. */
async function tapAll(page: Page, answer: Locator, name: string): Promise<number> {
  const count = await parts(answer);
  const known = new Set<string>();
  let taps = 0;
  for (let i = 0; i < count.marks + count.rows; i++) {
    if (i < count.marks && taps >= TAPS) continue;
    const row = i >= count.marks;
    await page.mouse.move(1, 1);
    const idle = await reads(answer);
    const under = await pointed(page, answer, i);
    // A part that reads nothing: a line of the drawing, or a row of a table that only shows numbers.
    if (!under || under.want === idle || known.has(under.want)) continue;
    const want = row ? new Set([under.want]) : await underFinger(page, answer, under.at, under.want, idle);
    if (!want.size) continue;
    await page.mouse.move(1, 1);
    await page.waitForTimeout(40);
    // A row may have moved now that the mouse is gone and the line above it reads what it read before.
    const at = (row && (await middle(answer, i))) || under.at;
    const what = `${name}, ${row ? "the row" : "the mark"} at ${at.map(Math.round).join(", ")}`;
    await page.touchscreen.tap(...at);
    await page.waitForTimeout(80);
    const got = await reads(answer);
    if (!want.has(got)) assert.equal(got, under.want, `${what} reads under a finger what it reads under a mouse`);
    known.add(under.want).add(got);
    const still = row ? await middle(answer, i) : null;
    // A row stays under the finger: it moves by less than half a row when the reading above it changes.
    if (still) assert.ok(Math.abs(still[1] - at[1]) < 16, `${what} stays where it is when it is read, and does not move to ${Math.round(still[1])}`);
    await inSight(page, answer, at[1], what);
    await page.waitForTimeout(220);
    await page.evaluate(() => scrollBy({ top: 40, behavior: "instant" }));
    await page.waitForTimeout(40);
    assert.equal(await reads(answer), got, `${what} is still read when the finger has lifted and the page has scrolled`);
    await inSight(page, answer, null, `${what}, scrolled on`);
    taps++;
  }
  return taps;
}

/** Holds that the sentence of each picture that plays and its buttons are on the screen together: the picture may be taller than the window, so the buttons come before it. The count of frames is beside the scrubber it counts for. */
async function together(answer: Locator, name: string): Promise<void> {
  const far = await answer.evaluate((a) =>
    [...a.querySelectorAll(".turbo-stage")].flatMap((stage) => {
      const [says, clock, scrubber, frame] = [".turbo-says", ".turbo-clock", ".turbo-clock input", ".turbo-frame"].map((part) => stage.querySelector(part)?.getBoundingClientRect());
      return says && clock && scrubber && frame ? [{ buttons: clock.bottom - says.top, beside: scrubber.top < frame.bottom && scrubber.bottom > frame.top }] : [];
    }),
  );
  for (const { buttons, beside } of far) {
    assert.ok(buttons > 0 && buttons < 400, `${name}: from the top of the sentence to the end of the buttons it is ${Math.round(buttons)} px`);
    assert.ok(beside, `${name}: the count of frames is beside the scrubber`);
  }
}

/** The server and the browser of every test here, started by the first one. */
let writer: Stack | undefined;
let store: Stack | undefined;
let shared: { stack: Stack; browser: Browser } | null = null;
async function start(): Promise<{ stack: Stack; browser: Browser }> {
  shared ??= { stack: await Stack.start({ models: MODELS }), browser: await chromium.launch() };
  return shared;
}
after(async () => {
  await shared?.browser.close();
  await shared?.stack.close();
  await writer?.close();
  await store?.close();
});

for (const path of LESSONS.filter((p) => !ELSEWHERE.includes(p))) {
  const title = path === "entities/relations"
    ? "on a phone entities/relations explains why its graph is a still picture"
    : `on a phone a tap in ${path} reads what a mouse reads there, and the words are on the screen`;
  test(title, { skip: !BUNDLES }, async () => {
    const { stack, browser } = await start();
    let url = stack.url;
    if (path === "retrieval/index-and-search") {
      const allow = ["CreateIndex", "IndexDocuments", "DeleteIndex", "DeleteCollection"].map((m) => "/turbo.search.v1.TurboSearchService/" + m);
      writer = await Stack.start({ models: [MODELS[0]], allow });
      url = writer.url;
    } else if (path === "retrieval/vocabulary-and-drift") {
      const allow = [
        ...["CreateIndex", "IndexDocuments", "DeleteIndex", "SetCollection", "DeleteCollection"].map((m) => "/turbo.search.v1.TurboSearchService/" + m),
        ...["LearnVocabulary", "DeleteVocabularyArtifact"].map((m) => "/turbo.vocabulary.v1.TurboVocabularyService/" + m),
      ];
      store = await Stack.start({ models: [MODELS[0]], allow, admin: true });
      url = store.url;
    }
    const errors: string[] = [];
    const page = await open(browser, PHONE, errors);
    if (TREES === `/learn/${path}`) await withTrees(page, [DETECTIVE, TELESCOPE, MASTS, OLD, ...STORY]);
    await page.goto(`${url}/learn/${path}`);
    await page.waitForFunction(() => [...document.querySelectorAll<HTMLElement>("figure.turbo-block")].every((b) => b.dataset.turboLive));
    await choose(page);
    const blocks = page.locator("figure.turbo-block:has(button.turbo-run)");
    const count = await blocks.count();
    assert.ok(count > 0, "the lesson has a block to run");
    // Only the server in learn-relations.test.ts has both models for the live graph.
    if (path === "entities/relations") {
      assert.equal(count, 1);
      assert.ok(await blocks.first().locator("button.turbo-run").isDisabled());
      assert.match(await blocks.first().innerText(), /No loaded model supports the open-span task/);
      assert.match(await page.locator(".lesson-server").innerText(), /No loaded model supports the relation task/);
      assert.ok(await blocks.first().locator("img").evaluate((e) => (e as HTMLImageElement).naturalWidth > 0));
      assert.deepEqual(errors, []);
      await page.context().close();
      return;
    }
    for (let n = 0; n < count; n++) {
      const name = `run ${await blocks.nth(n).getAttribute("data-turbo-name")}, block ${n + 1}`;
      const answer = blocks.nth(n).locator(".turbo-answer");
      // The first two pictures are live. This server has no GLiNER model for the third.
      if (path === "entities/three-ways" && n === 2) {
        const block = blocks.nth(n);
        assert.ok(await block.locator("button.turbo-run").isDisabled());
        assert.match(await block.locator(".turbo-off").innerText(), /GLiNER.*terms.*turbo:gliner/);
        assert.equal(await block.locator("img").count(), 1);
        continue;
      }
      // A block for a GPU is off on this server. It draws what another block of its lesson draws without one, and that is tapped.
      if ((await blocks.nth(n).locator(".turbo-off").allTextContents()).join().includes("This server is built for the CPU alone.")) continue;
      // The optional model runs in learn-salience.test.ts under its own terms.
      if (path === "retrieval/keywords-and-sparse" && n === 1 && (await blocks.nth(n).locator(".turbo-off").allTextContents()).join().includes("local OpenSearch sparse model")) continue;
      // On a busy machine a short deadline passes before there is much to read, so a block with a deadline gets the longest it offers.
      const deadline = blocks.nth(n).locator("label.turbo-pick", { hasText: "Deadline" }).locator("select");
      if (await deadline.count()) await deadline.selectOption({ index: (await deadline.locator("option").count()) - 1 });
      await press(blocks.nth(n));
      await scrolled(page);
      await together(answer, name);
      const tapped = await tapAll(page, answer, name);
      if (await answer.locator(LINE).count()) assert.ok(tapped >= 3, `${name}: ${tapped} of its parts were read and tapped`);
    }
    assert.deepEqual(errors, []);
    await page.context().close();
  });
}

test("the bar follows a table walked with the keys, clear of the row, and goes at Escape, when the line is in sight and with a new answer", { skip: !BUNDLES }, async () => {
  const { stack, browser } = await start();
  const errors: string[] = [];
  const page = await open(browser, { width: 1280, height: 700, reducedMotion: "reduce" }, errors);
  const block = (await openLesson(page, stack.url, "/learn/start/views-and-offsets", 2))("views");
  await run(block);
  const answer = block.locator(".turbo-answer");
  const table = answer.locator(".turbo-scroll:has(table)").last();
  const rows = table.locator("tbody tr");
  const settled = (): Promise<void> => page.waitForTimeout(80);
  await table.evaluate((t) => (t as HTMLElement).focus());
  for (const key of ["End", "ArrowUp", "Home", "ArrowDown", "End"]) {
    await page.keyboard.press(key);
    await settled();
    const row = await rows.evaluateAll((all) => {
      const lit = all.find((r) => r.classList.contains("lit"))?.getBoundingClientRect();
      return lit ? [lit.top, lit.bottom] : [];
    });
    assert.equal(row.length, 2, `${key} lights a row`);
    await inSight(page, answer, row[0], `the row ${key} walks to`);
    await inSight(page, answer, row[1], `the row ${key} walks to`);
  }
  assert.ok(await bar(page), "the last row of the table is far from the line");

  // Escape lets go of the row, and the bar goes with it.
  await page.keyboard.press("Escape");
  await settled();
  assert.equal(await bar(page), null);

  // A mouse on a row: the pointer goes through the bar, and Escape puts it away until something else is read.
  const [first, second] = [rows.nth((await rows.count()) - 2), rows.last()];
  await second.scrollIntoViewIfNeeded();
  await first.hover();
  await settled();
  const shown = await bar(page);
  if (!shown) throw new Error("no bar for a row under the mouse");
  assert.equal(await page.evaluate((y) => document.elementFromPoint(innerWidth / 2, y)?.closest(".turbo-readbar") ?? null, (shown.top + shown.bottom) / 2), null, "the pointer goes through the bar");
  await page.keyboard.press("Escape");
  await settled();
  assert.equal(await bar(page), null, "Escape puts the bar away");
  await second.hover();
  await settled();
  assert.equal((await bar(page))?.text, await reads(answer), "the next reading brings it back");

  // A row the keys walk to stays read while the page scrolls. When the line itself comes into sight, the bar goes.
  await page.mouse.move(1, 1);
  await table.evaluate((t) => (t as HTMLElement).focus({ preventScroll: true }));
  await page.keyboard.press("End");
  await answer.locator(LINE).first().evaluate((l) => l.scrollIntoView({ block: "center", behavior: "instant" }));
  await settled();
  assert.equal(await bar(page), null);
  await second.scrollIntoViewIfNeeded();
  await settled();
  assert.ok(await bar(page), "and comes back when the line is out of sight again");

  // Out of the figure, and with a new answer, there is nothing to read.
  // With a compact font part of the answer may still be visible at the top of the page.
  await answer.evaluate((a) => scrollBy({ top: Math.ceil(a.getBoundingClientRect().bottom) + 1, behavior: "instant" }));
  assert.ok(await answer.evaluate((a) => a.getBoundingClientRect().bottom <= 0));
  await settled();
  assert.equal(await bar(page), null, "the figure has left the window");
  await second.scrollIntoViewIfNeeded();
  await settled();
  assert.ok(await bar(page));
  await answer.evaluate((a) => a.replaceChildren());
  await settled();
  assert.equal(await bar(page), null, "the answer has gone");
  assert.deepEqual(errors, []);
  await page.context().close();
});
