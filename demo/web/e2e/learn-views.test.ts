// The lesson "Views and offsets" in a real browser against the runner's
// own server (scripts/e2e-web.sh). Both blocks call
// AnalyzeDocumentProgressive with named steps and no model, so the
// runner's small stack answers them as a reader's server would: these
// tests hold how the page and its two figures behave, and
// learn-views-numbers.test.ts holds the lesson's numbers on the same
// stack. Nothing here is skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import {
  boxes,
  clockButton,
  counter,
  frameCount,
  htmlTable,
  lessonText,
  litRows,
  narration,
  narrations,
  oneTableStop,
  open,
  openLesson,
  outsideBlocks,
  pictureLeft,
  pointed,
  run,
  scrolled,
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
const PATH = "/learn/start/views-and-offsets";
const LESSON = lessonText(PATH);

/** A line of a block's box as the text it stands for: `\u{AD}` is the one character U+00AD, as the lesson says. */
const unescape = (line: string): string => line.replace(/\\u\{([0-9a-fA-F]{1,6})\}/g, (_, hex: string) => String.fromCodePoint(Number.parseInt(hex, 16)));

const VIEW_LINES = LESSON.runs[0].lines.get("text") ?? [];
const OFFSET_LINES = LESSON.runs[1].lines.get("text") ?? [];
const VIEW_TEXT = VIEW_LINES.map(unescape).join("\n");
const OFFSET_TEXT = OFFSET_LINES.map(unescape).join("\n");

/**
 * The frames of `run views` for the lesson's text (viz/viewstory.ts): the
 * text, its marks, the view, one frame per kind of change (invisible
 * characters, white space, compatibility characters, a letter and its accent),
 * the words, the first word written differently and its twin, and the
 * closing frame. Folding adds the kind "a capital letter".
 */
const VIEW_FRAMES = 11;
const FOLDED_FRAMES = 12;
/**
 * The frames of `run offsets` for the lesson's line (viz/offsetstory.ts):
 * the opening, the ten characters where the counts agree, one frame after
 * each of `£`, the elephant and the first Japanese character, one word,
 * and the closing frame.
 */
const OFFSET_FRAMES = 7;

/** The step that finds the words, which both blocks send last. */
const WORDS = "turbo-tokenize:uax29-untyped";

interface Blocks {
  views: Locator;
  offsets: Locator;
}

async function lesson(page: Page): Promise<Blocks> {
  const find: Find = await openLesson(page, BASE, PATH, 2);
  return { views: find("views"), offsets: find("offsets") };
}

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onLesson(o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    await body(page, await lesson(page));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** The views block's Capital letters menu, and the offsets block's Count in menu. */
const menu = (block: Locator): Locator => block.locator("label.turbo-pick select");
/** The figure of `run views` above its tables, its two panels and its card. */
const stage = (views: Locator): Locator => views.locator(".vt-stage");
/**
 * The reading line of `run views`, under the clock: what the reader points
 * at or chose, in both texts. Its hidden copy, which keeps its room, is a
 * `p.vt-room` beside it and never matched.
 */
const reads = (views: Locator): Locator => views.locator(".vt-reads-box > p.vt-reads");
/** What the reading line says while nothing is pointed at or chosen. */
const IDLE = "Point at a word in either text to see where it is in the other.";
/** The last frame's narration of `run views` (viz/viewstory.ts). */
const LAST_SAYS = "Each word of the view is joined to its place in the text you sent.";
const panel = (views: Locator, side: "upper" | "lower"): Locator => views.locator(`.vt-${side} .vt-text`);
const cardCells = (views: Locator): Locator => views.locator(".vt-card .turbo-card-box svg g.cell");
/** The two tables under `run views`. */
const changeTable = (views: Locator): Locator => views.locator('.vt-tables table[aria-labelledby$="-changes"]');
const wordTable = (views: Locator): Locator => views.locator('.vt-tables table[aria-labelledby$="-words"]');
/** The ladder of `run offsets`, its counters and its table. */
const ladder = (offsets: Locator): Locator => offsets.locator("svg.turbo-ladder");
const offsetTable = (offsets: Locator): Locator => offsets.locator("table.turbo-offsets-table");
const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";

/** What a text holds before character `i` (counted in code points): its place in bytes, UTF-16 units and code points, counted here. */
function placeAt(text: string, i: number): [number, number, number] {
  const before = [...text].slice(0, i).join("");
  return [new TextEncoder().encode(before).length, before.length, i];
}

/** The reading line of the offsets figure before character `i` of `text`, as far as its place: `byte 12, UTF-16 unit 11, code point 11`. */
function placeSays(text: string, i: number): string {
  const [b, u, p] = placeAt(text, i);
  return `byte ${b}, UTF-16 unit ${u}, code point ${p}`;
}

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the views lesson opens with its two run blocks on, nothing missing and no error (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, { views, offsets }) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Views and offsets");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 2);
        assert.deepEqual(LESSON.runs.map((r) => r.name), ["views", "offsets"]);
        for (const block of [views, offsets]) {
          assert.equal(await block.getAttribute("data-turbo-live"), "on");
          assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
          assert.equal(await block.locator(".turbo-off").count(), 0);
        }
        // The lesson needs no model, so the page lists nothing as missing.
        assert.ok(!/^needs:/m.test(LESSON.text), "the lesson names no needs");
        LESSON.says("This lesson needs no model.");
        assert.equal(await page.locator(".need-why, ul.lesson-missing, .unmet").count(), 0);
      });
    });
  }
}

test("the first Run button is on the first screen at 1280 by 800", async () => {
  await onLesson({ width: 1280, height: 800 }, async (page, { views }) => {
    // The line that lists the server's devices is as long as the machine's own names, so it is taken out
    // and given the room two lines of it need, as the similarity lesson's test does.
    const devices = page.locator(".lesson-server");
    await devices.waitFor();
    const two = await devices.evaluate((d) => {
      const line = parseFloat(getComputedStyle(d).lineHeight) || 22;
      (d as HTMLElement).style.display = "none";
      return 2 * line + 24;
    });
    const button = await views.locator("button.turbo-run").boundingBox();
    if (!button) throw new Error("the first Run button has no box");
    const [top, high] = await page.evaluate(() => [window.scrollY, window.innerHeight]);
    assert.equal(top, 0);
    assert.ok(button.y >= 0 && button.y + button.height + two <= high, `the first Run button runs from ${button.y} to ${button.y + button.height} px, with ${two} px for the devices' line, in a window ${high} px high`);
  });
});

test("each block's box holds the lesson's lines as the lesson writes them, escapes and all", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { views, offsets }) => {
    assert.equal(VIEW_LINES.length, 3, "three lines in the first block");
    assert.equal(await boxes(views).count(), 1);
    assert.equal(await boxes(views).inputValue(), VIEW_LINES.join("\n"));
    for (const escape of ["\\u{AD}", "\\u{A0}", "\\u{FB01}", "\\u{301}", "\\u{2019}"]) assert.ok((await boxes(views).inputValue()).includes(escape), `the box writes ${escape}`);
    LESSON.says("The box writes the odd characters by number so that you can see them: `\\u{AD}` stands for the one character U+00AD.");
    assert.equal(await boxes(offsets).count(), 1);
    assert.equal(await boxes(offsets).inputValue(), OFFSET_LINES.join("\n"));
  });
});

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  for (const which of ["views", "offsets"] as const) {
    test(`Run on the ${which} block answers and brings the answer into view, never past its first line, with its clock in view (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, async () => {
      await onLesson({ width: 1280, height: 800, reducedMotion }, async (page, blocks) => {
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
        const frames = await frameCount(block);
        assert.equal(frames, which === "views" ? VIEW_FRAMES : OFFSET_FRAMES);
        if (reducedMotion === "reduce") {
          // The figure opens on its last frame, with no Play.
          assert.equal(await counter(block).textContent(), `Frame ${frames} of ${frames}`);
          assert.equal(await clockButton(block, "play").isVisible(), false);
          assert.equal(await clockButton(block, "step").isDisabled(), true);
          assert.equal(await scrubber(block).inputValue(), String(frames - 1));
        } else {
          assert.equal(await clockButton(block, "play").textContent(), "Pause", "it plays after Run");
        }
      });
    });
  }
}

test("Show the call lists the steps, the text with its real characters and the typed result the lesson describes, for both blocks and with folding", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { views, offsets }) => {
    /** A text as the call lists it: in quotes, cut at 80 characters. */
    const listed = (text: string): string => `"${text.length > 80 ? `${text.slice(0, 79)}\u2026` : text}"`;
    let call = await shownCall(views);
    assert.equal(call.get("steps"), `["turbo:normalize", "${WORDS}"]`);
    assert.equal(call.get("text"), listed(VIEW_TEXT));
    assert.ok(call.get("text")?.includes("\u00ad") && !call.get("text")?.includes("\\u{"), "the call sends the characters, not their escapes");
    assert.equal(call.get("typed_result"), "{view: 1}", "the answer on the last view, view 1");
    assert.equal(call.get("model"), "not set", "no model");
    LESSON.says("expand **Show the call** to see them, with the step that finds the words last.");
    // Fold to lower case adds the folding step after the first one, and asks for view 2.
    await menu(views).selectOption("yes");
    call = await shownCall(views);
    assert.equal(call.get("steps"), `["turbo:normalize", "turbo:normalize:case-fold", "${WORDS}"]`);
    assert.equal(call.get("typed_result"), "{view: 2}");
    LESSON.says("Set **Capital letters** back to **Keep them** before you go on: the rest of this lesson reads the view with its capitals.");
    LESSON.says("Two normalization steps ran this time: `turbo:normalize` as before, and then `turbo:normalize:case-fold`");
    // The offsets block: the words alone, on view 0, in the unit asked.
    call = await shownCall(offsets);
    assert.equal(call.get("steps"), `["${WORDS}"]`);
    assert.equal(call.get("text"), listed(OFFSET_TEXT));
    assert.equal(call.get("typed_result"), "{offsets: OFFSET_MODE_UTF16}", "view 0 is the default and is not sent");
    assert.equal(call.get("model"), "not set");
    LESSON.says("The unit is a field of the request, as the view is: expand **Show the call** and find the row `typed_result`, which reads `{offsets: OFFSET_MODE_UTF16}` when you count in UTF-16 units. Two things are not listed there, because a request gets them when it names nothing: UTF-8 bytes, and view 0, which this block asks for.");
    assert.ok(!(call.get("typed_result") ?? "").includes("view"), "no view is listed");
    await menu(offsets).selectOption("code-point");
    assert.equal((await shownCall(offsets)).get("typed_result"), "{offsets: OFFSET_MODE_CODE_POINT}");
    await menu(offsets).selectOption("utf8");
    // UTF-8 is the default unit, so the message is sent with no field set.
    assert.equal((await shownCall(offsets)).get("typed_result"), "{}");
    // And UTF-16 units chosen again read as the lesson says.
    await menu(offsets).selectOption("utf16");
    assert.equal((await shownCall(offsets)).get("typed_result"), "{offsets: OFFSET_MODE_UTF16}");
  });
});

test("the views block plays 11 frames by itself, and Pause, Step, Back and the scrubber move it a frame at a time, its narration with it", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { views }) => {
    await run(views);
    assert.equal(await frameCount(views), VIEW_FRAMES);
    const play = clockButton(views, "play");
    assert.equal(await play.textContent(), "Pause");
    assert.equal(await counter(views).textContent(), `Frame 1 of ${VIEW_FRAMES}`);
    assert.equal(await ticked(views, `Frame 1 of ${VIEW_FRAMES}`, 20000), `Frame 2 of ${VIEW_FRAMES}`);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    const paused = (await counter(views).textContent()) ?? "";
    await views.page().waitForTimeout(4500);
    assert.equal(await counter(views).textContent(), paused, "paused, the clock stays");
    await seek(views, 4);
    await clockButton(views, "step").click();
    assert.equal(await counter(views).textContent(), `Frame 6 of ${VIEW_FRAMES}`);
    await clockButton(views, "back").click();
    await clockButton(views, "back").click();
    assert.equal(await counter(views).textContent(), `Frame 4 of ${VIEW_FRAMES}`);
    const said = await narrations(views);
    said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
    for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
    assert.match(said[0], /^This is the text as it was sent: 3 lines, \d+ bytes\.$/);
    assert.equal(said[VIEW_FRAMES - 1], LAST_SAYS);
    assert.equal(await views.locator(".vt-says").count(), 1, "one narration; its room is kept by hidden copies of another class");
    await seek(views, 3);
    assert.equal(await narration(views).textContent(), said[3]);
    await seek(views, 0);
    assert.equal(await clockButton(views, "back").isDisabled(), true);
    await seek(views, VIEW_FRAMES - 1);
    assert.equal(await clockButton(views, "step").isDisabled(), true);
    // Play takes the story up again from where it is.
    await seek(views, 2);
    await play.click();
    assert.equal(await ticked(views, `Frame 3 of ${VIEW_FRAMES}`, 20000), `Frame 4 of ${VIEW_FRAMES}`);
  });
});

test("the views card is never empty, and the figure is as tall on every frame, so nothing under it moves", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { views }) => {
    await run(views);
    const heights: number[] = [];
    const below: number[] = [];
    for (let n = 0; n < VIEW_FRAMES; n++) {
      await seek(views, n);
      await views.page().waitForTimeout(80);
      assert.ok((await cardCells(views).count()) > 0, `the card is empty on frame ${n + 1}`);
      const box = await stage(views).boundingBox();
      const tables = await views.locator(".vt-tables").boundingBox();
      if (!box || !tables) throw new Error("the figure has no box");
      heights.push(Math.round(box.height));
      below.push(Math.round(tables.y - box.y));
    }
    assert.deepEqual(heights, heights.map(() => heights[0]), `the figure's height by frame: ${heights.join(", ")}`);
    assert.deepEqual(below, below.map(() => below[0]), `the tables' place under the figure by frame: ${below.join(", ")}`);
  });
});

test("the two panels of the views figure are Tab stops, and the arrow keys, Home, End and Escape walk the words with the reading line", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { views }) => {
    await run(views);
    // Tab from Run reaches both panels.
    await views.locator("button.turbo-run").focus();
    const reached = new Set<string>();
    for (let i = 0; i < 40 && reached.size < 2; i++) {
      await page.keyboard.press("Tab");
      const side = await page.evaluate(() => {
        const a = document.activeElement;
        return a?.matches(".vt-text") ? (a.closest(".vt-upper") ? "upper" : "lower") : "";
      });
      if (side) reached.add(side);
    }
    assert.deepEqual([...reached].sort(), ["lower", "upper"], "Tab reaches both panels");
    const words = Number(await wordTable(views).locator("tbody tr th").count());
    assert.equal(await reads(views).textContent(), IDLE);
    for (const side of ["upper", "lower"] as const) {
      await panel(views, side).focus();
      await page.keyboard.press("Home");
      const first = (await reads(views).textContent()) ?? "";
      assert.match(first, /^"Passe(\\u\{AD\})?par(\\u\{AD\})?tout": bytes 0 to 16 in the text you sent, bytes 0 to 12 in the view\./, side);
      assert.equal(await views.locator('.vt-pair .vt-word.lit[data-word="0"]').count(), 2, `Home lights the first word in both panels (${side})`);
      await page.keyboard.press("ArrowRight");
      const second = (await reads(views).textContent()) ?? "";
      assert.notEqual(second, first);
      assert.equal(await views.locator('.vt-pair .vt-word.lit[data-word="1"]').count(), 2);
      await page.keyboard.press("ArrowLeft");
      assert.equal(await reads(views).textContent(), first);
      await page.keyboard.press("End");
      const last = (await reads(views).textContent()) ?? "";
      assert.notEqual(last, first);
      assert.equal(await views.locator(".vt-pair .vt-word.lit").first().getAttribute("data-word"), String(words - 1));
      // A lit word's row in the words table is lit with it, and the narration stays the frame's.
      assert.equal(await wordTable(views).locator("tbody tr.lit").count(), 1);
      assert.equal(await narration(views).textContent(), LAST_SAYS);
      await page.keyboard.press("Escape");
      assert.equal(await reads(views).textContent(), IDLE, "Escape brings the idle line back");
      assert.equal(await views.locator(".vt-pair .vt-word.lit").count(), 0);
    }
  });
});

test("a click or an arrow key makes the reading line polite, and Escape brings the idle text and off back", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { views }) => {
    await run(views);
    const live = (): Promise<string | null> => reads(views).getAttribute("aria-live");
    assert.equal(await live(), "off");
    assert.equal(await reads(views).getAttribute("role"), null, "the reading line is no status");
    await panel(views, "lower").focus();
    await page.keyboard.press("ArrowRight");
    assert.equal(await live(), "polite", "after an arrow key");
    await page.keyboard.press("Escape");
    assert.deepEqual([await reads(views).textContent(), await live()], [IDLE, "off"]);
    await views.locator('.vt-upper .vt-word[data-word="2"]').click();
    // The pointer still rests on the word it clicked: move it off, so the click alone holds the focus.
    await page.mouse.move(2, 2);
    assert.match((await reads(views).textContent()) ?? "", /^".+": bytes \d+ to \d+ in the text you sent/);
    assert.equal(await live(), "polite", "after a click");
    await panel(views, "upper").focus();
    await page.keyboard.press("Escape");
    assert.deepEqual([await reads(views).textContent(), await live()], [IDLE, "off"]);
  });
});

test("while the pointer rests on a word and the views figure plays, the narration moves on frame by frame and the reading line names the word, off", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { views }) => {
    await run(views);
    // The words show from the frame that finds them: let the story run there, then point at a word and let it play.
    await clockButton(views, "play").click();
    await seek(views, VIEW_FRAMES - 4);
    await views.locator('.vt-lower .vt-word[data-word="2"]').hover();
    const word = (await reads(views).textContent()) ?? "";
    assert.match(word, /^".+": bytes \d+ to \d+ in the text you sent/);
    assert.equal(await reads(views).getAttribute("aria-live"), "off", "a passing pointer is not read aloud");
    // Play without moving the pointer or scrolling the page, so the pointer stays on the word.
    await clockButton(views, "play").evaluate((b) => (b as HTMLButtonElement).click());
    assert.equal(await clockButton(views, "play").textContent(), "Pause");
    const said: string[] = [(await narration(views).textContent()) ?? ""];
    let was = (await counter(views).textContent()) ?? "";
    for (let k = 0; k < 3; k++) {
      was = await ticked(views, was, 20000);
      said.push((await narration(views).textContent()) ?? "");
      assert.equal(await reads(views).textContent(), word, `the reading line still names the word at ${was}`);
      assert.equal(await reads(views).getAttribute("aria-live"), "off");
    }
    for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `the narration did not change at frame ${n}`);
    for (const s of said) {
      assert.notEqual(s, "");
      assert.notEqual(s, word, "the narration is never the reading line");
    }
    assert.equal(said[said.length - 1], LAST_SAYS);
  });
});

for (const height of [800, 900]) {
  for (const reducedMotion of ["no-preference", "reduce"] as const) {
    test(`after Run at 1280 by ${height} the views narration, both panels and the whole clock are in the window together (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, async () => {
      await onLesson({ width: 1280, height, reducedMotion }, async (page, { views }) => {
        await run(views);
        await scrolled(page);
        const high = await page.evaluate(() => window.innerHeight);
        for (const [name, part] of [
          ["the narration", narration(views)],
          ["the upper panel", views.locator(".vt-upper")],
          ["the lower panel", views.locator(".vt-lower")],
          ["the clock", views.locator(".vt-stage > .turbo-clock")],
        ] as [string, Locator][]) {
          const box = await part.boundingBox();
          if (!box) throw new Error(`${name} has no box`);
          assert.ok(box.y >= 0 && box.y + box.height <= high, `${name} runs from ${Math.round(box.y)} to ${Math.round(box.y + box.height)} px in a window ${high} px high`);
        }
        // The order the page builds the stage in: narration, panels, clock, key, reading line, card.
        const order = await stage(views).evaluate((s) => [...s.children].map((c) => ["vt-says-box", "vt-pair", "turbo-clock", "vt-legend", "vt-reads-box", "vt-card"].find((k) => c.classList.contains(k)) ?? c.className));
        assert.deepEqual(order, ["vt-says-box", "vt-pair", "turbo-clock", "vt-legend", "vt-reads-box", "vt-card"]);
      });
    });
  }
}

test("pointing at a word, a mark and a table row of the views figure reads what the keys read", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { views }) => {
    await run(views);
    const away = async (): Promise<void> => page.mouse.move(2, 2);
    const line = async (): Promise<string> => (await reads(views).textContent()) ?? "";
    // What the keys read for the second word.
    await panel(views, "lower").focus();
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowRight");
    const keyed = await line();
    await page.keyboard.press("Escape");
    assert.equal(await line(), IDLE);
    // The same word pointed at, in each panel and in its table row.
    for (const side of ["upper", "lower"] as const) {
      await views.locator(`.vt-${side} .vt-word[data-word="1"]`).hover();
      assert.equal(await line(), keyed, `pointing at the word in the ${side} panel`);
      assert.equal(await narration(views).textContent(), LAST_SAYS, "the narration stays the frame's");
      await away();
      assert.equal(await line(), IDLE, "the line goes back when the pointer leaves");
    }
    const view = /bytes (\d+) to (\d+) in the view/.exec(keyed);
    if (!view) throw new Error(`the reading line names no bytes of the view: ${keyed}`);
    const rows = await htmlTable(wordTable(views));
    const at = rows.findIndex((r) => r[1] === `${view[1]}..${view[2]}`);
    assert.ok(at >= 0, `no row of the words table is at ${view[1]}..${view[2]}`);
    await wordTable(views).locator("tbody tr").nth(at).hover();
    assert.equal(await line(), keyed, "pointing at the word's row");
    await away();
    // A mark that stands between two words, in the upper panel and as its row of the changes table.
    const marks = views.locator(".vt-upper .vt-mark");
    const loose = await marks.evaluateAll((ms) => ms.findIndex((m) => !m.closest(".vt-word")));
    assert.ok(loose >= 0, "a change between two words");
    await marks.nth(loose).hover();
    const pointedMark = await line();
    assert.match(pointedMark, /in the text you sent/);
    assert.notEqual(pointedMark, IDLE);
    assert.equal(await views.locator(".vt-pair .vt-mark.lit").count(), 2, "the mark is lit in both panels");
    await away();
    await changeTable(views).locator("tbody tr").nth(loose).hover();
    assert.equal(await line(), pointedMark, "pointing at the mark's row");
    assert.equal(await views.locator(".vt-pair .vt-mark.lit").count(), 2);
    await away();
    // A click holds the focus after the pointer leaves, until Escape.
    await views.locator('.vt-lower .vt-word[data-word="1"]').click();
    await away();
    assert.equal(await line(), keyed);
    await panel(views, "lower").focus();
    await page.keyboard.press("Escape");
    assert.equal(await line(), IDLE);
  });
});

test("Fold to lower case gives 12 frames and 15 changes, and Keep them gives the lesson's 11 again", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { views }) => {
    assert.deepEqual(await menu(views).evaluate((s) => [...(s as HTMLSelectElement).options].map((o) => o.text)), ["Keep them", "Fold to lower case"]);
    LESSON.says("set **Capital letters** to **Fold to lower case** and click **Run**.");
    await menu(views).selectOption("yes");
    assert.equal(await status(views).textContent(), "Changed. Press Run.");
    await run(views);
    assert.equal(await frameCount(views), FOLDED_FRAMES);
    assert.match(await note(views), /, 15 changes, /);
    assert.equal(await changeTable(views).locator("tbody tr").count(), 15);
    await menu(views).selectOption("no");
    await run(views);
    assert.equal(await frameCount(views), VIEW_FRAMES);
    assert.equal(await changeTable(views).locator("tbody tr").count(), 10);
  });
});

test("a line of plain ASCII tells the story with no change, and every word is at the same bytes in both texts", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { views }) => {
    const plain = "Phileas Fogg left London on the second of October.";
    await boxes(views).fill(plain);
    await run(views);
    const said = await narrations(views);
    assert.deepEqual(said, [
      `This is the text as it was sent: 1 line, ${plain.length} bytes.`,
      "The server's view of this text is the text itself: nothing in it needed normalizing.",
      "The server found 9 words in the view.",
      LAST_SAYS,
    ]);
    assert.equal(await changeTable(views).count(), 0, "no table of changes");
    assert.equal(await views.locator(".vt-legend").count(), 0, "no key of kinds");
    const rows = await htmlTable(wordTable(views));
    assert.equal(rows.length, 9);
    for (const r of rows) assert.equal(r[1], r[2], `${r[0]} is at the same bytes in both`);
  });
});

test("the offsets block plays its frames by itself, and Pause, Step, Back and the scrubber move it, its narration with it", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { offsets }) => {
    await run(offsets);
    assert.equal(await frameCount(offsets), OFFSET_FRAMES);
    const play = clockButton(offsets, "play");
    assert.equal(await play.textContent(), "Pause");
    assert.equal(await ticked(offsets, `Frame 1 of ${OFFSET_FRAMES}`, 20000), `Frame 2 of ${OFFSET_FRAMES}`);
    await play.click();
    const paused = (await counter(offsets).textContent()) ?? "";
    await offsets.page().waitForTimeout(4500);
    assert.equal(await counter(offsets).textContent(), paused);
    await seek(offsets, 2);
    await clockButton(offsets, "step").click();
    assert.equal(await counter(offsets).textContent(), `Frame 4 of ${OFFSET_FRAMES}`);
    await clockButton(offsets, "back").click();
    assert.equal(await counter(offsets).textContent(), `Frame 3 of ${OFFSET_FRAMES}`);
    const said = await narrations(offsets);
    said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
    for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
    assert.match(said[0], /^An offset is a count from the start of the text\./);
    // The frames stop after `£`, the elephant and the first Japanese character.
    assert.match(said[2], /^"£" takes 2 bytes and 1 UTF-16 unit\./);
    assert.match(said[3], /^"🐘" takes 4 bytes and 2 UTF-16 units, and it is still 1 code point\./);
    assert.match(said[4], /^"フ" takes 3 bytes and 1 UTF-16 unit\./);
    await seek(offsets, 0);
    assert.equal(await clockButton(offsets, "back").isDisabled(), true);
    await seek(offsets, OFFSET_FRAMES - 1);
    assert.equal(await clockButton(offsets, "step").isDisabled(), true);
  });
});

test("the ladder is one Tab stop, Left and Right move its cursor a character, and the three counters run apart after £, the elephant and a Japanese character", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { offsets }) => {
    await run(offsets);
    assert.equal(await tabStops(offsets.locator(".turbo-ladder-wrap")), 1, "the ladder's frame holds one Tab stop");
    const chars = [...OFFSET_TEXT];
    const line = pointed(offsets);
    const values = offsets.locator(".turbo-counters .counter .value");
    /** The three counters once they have stopped rolling. */
    const counters = async (want: [number, number, number]): Promise<void> => {
      const handle = await offsets.locator(".turbo-counters").elementHandle();
      await page.waitForFunction(([c, w]) => [...(c as Element).querySelectorAll(".value")].map((v) => v.textContent).join(" ") === w, [handle, want.join(" ")] as const, { timeout: 3000 }).catch(() => undefined);
      assert.deepEqual(await values.allTextContents(), want.map(String));
    };
    await ladder(offsets).focus();
    await page.keyboard.press("Home");
    assert.equal(await ladder(offsets).getAttribute("aria-valuenow"), "0");
    assert.equal(await line.textContent(), `Before "F": ${placeSays(OFFSET_TEXT, 0)}. "Fogg": bytes 0 to 4, UTF-16 units 0 to 4, code points 0 to 4.`);
    await counters([0, 0, 0]);
    // Each Right moves one character, and the line reads the place the page counts here.
    const pound = chars.indexOf("£");
    for (let i = 1; i <= pound; i++) {
      await page.keyboard.press("ArrowRight");
      assert.equal(await ladder(offsets).getAttribute("aria-valuenow"), String(i));
      assert.ok(((await line.textContent()) ?? "").includes(placeSays(OFFSET_TEXT, i)), `at ${i}: ${await line.textContent()}`);
    }
    await counters([pound, pound, pound]);
    for (const [after, name] of [
      [pound + 1, "£"],
      [chars.indexOf("🐘") + 1, "the elephant"],
      [chars.indexOf("フ") + 1, "フ"],
    ] as [number, string][]) {
      await page.keyboard.press("Home");
      for (let i = 0; i < after; i++) await page.keyboard.press("ArrowRight");
      const at = placeAt(OFFSET_TEXT, after);
      assert.ok(((await line.textContent()) ?? "").includes(placeSays(OFFSET_TEXT, after)), `after ${name}: ${await line.textContent()}`);
      await counters(at);
      const before = placeAt(OFFSET_TEXT, after - 1);
      assert.ok(at[0] - before[0] > 1, `${name} takes more than one byte, so the byte counter runs ahead`);
    }
    // Left goes back one character.
    await page.keyboard.press("ArrowLeft");
    assert.ok(((await line.textContent()) ?? "").includes(placeSays(OFFSET_TEXT, chars.indexOf("フ"))));
    await page.keyboard.press("End");
    assert.equal(await ladder(offsets).getAttribute("aria-valuenow"), String(chars.length));
    assert.equal(await line.textContent(), `At the end of the text: ${placeSays(OFFSET_TEXT, chars.length)}.`);
    // Tab leaves the ladder's frame, and Shift+Tab comes back to the ladder.
    await page.keyboard.press("Tab");
    assert.equal(await offsets.locator(".turbo-ladder-wrap").evaluate((w) => w.contains(document.activeElement)), false);
    await page.keyboard.press("Shift+Tab");
    assert.equal(await ladder(offsets).evaluate((s) => document.activeElement === s), true);
  });
});

test("pointing at a character of the ladder and at a row of the offsets table reads that place and that word", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { offsets }) => {
    await run(offsets);
    const chars = [...OFFSET_TEXT];
    const cells = ladder(offsets).locator("g.cell");
    assert.equal(await cells.count(), chars.length, "a cell per character");
    for (const i of [0, chars.indexOf("£"), chars.indexOf("🐘"), chars.indexOf("象")]) {
      await cells.nth(i).hover();
      const says = (await pointed(offsets).textContent()) ?? "";
      assert.ok(says.startsWith(`Before "${chars[i]}": ${placeSays(OFFSET_TEXT, i)}.`), `pointing at character ${i}: ${says}`);
      assert.equal(await ladder(offsets).getAttribute("aria-valuenow"), String(i));
    }
    const rows = await htmlTable(offsetTable(offsets));
    const trs = offsetTable(offsets).locator("tr:has(td)");
    for (const k of [0, 5, rows.length - 1]) {
      await page.mouse.move(2, 2);
      await trs.nth(k).hover();
      const [word, b, u, p] = rows[k];
      const says = (await pointed(offsets).textContent()) ?? "";
      const range = (s: string): string => s.replace("..", " to ");
      assert.ok(says.endsWith(`"${word}": bytes ${range(b)}, UTF-16 units ${range(u)}, code points ${range(p)}.`), `pointing at row ${k + 1}: ${says}`);
      assert.match((await trs.nth(k).getAttribute("class")) ?? "", /(^| )lit( |$)/);
    }
  });
});

test("the offsets table is one Tab stop whose arrow keys walk its words, moving the ladder's cursor, in each unit it is drawn again for", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { offsets }) => {
    for (const unit of ["utf16", "utf8"]) {
      await menu(offsets).selectOption(unit);
      await run(offsets);
      const box = offsets.locator("div.turbo-scroll:has(> table.turbo-offsets-table)");
      assert.equal(await box.count(), 1, "one table of words");
      await oneTableStop(page, box, `${unit} offsets`);
      // The pointer away from the ladder (one resting on it moves the cursor whenever the page under it scrolls), and the clock on a frame of its own.
      await page.mouse.move(2, 2);
      await seek(offsets, (await frameCount(offsets)) - 2);
      const before = [(await pointed(offsets).textContent()) ?? "", await ladder(offsets).getAttribute("aria-valuenow")];
      const rows = await htmlTable(offsetTable(offsets));
      const chars = [...OFFSET_TEXT];
      const range = (s: string): string => s.replace("..", " to ");
      const walked = async (k: number): Promise<void> => {
        const [word, b, u, p] = rows[k];
        const says = (await pointed(offsets).textContent()) ?? "";
        assert.ok(says.endsWith(`"${word}": bytes ${range(b)}, UTF-16 units ${range(u)}, code points ${range(p)}.`), `${unit}, row ${k + 1} walked to: ${says}`);
        // The ladder's cursor stands before the word's first character.
        const from = Number(await ladder(offsets).getAttribute("aria-valuenow"));
        assert.ok(says.startsWith(`Before "${chars[from]}": `), `${unit}, row ${k + 1}: the cursor at ${from} is not before the word: ${says}`);
        assert.deepEqual(await offsetTable(offsets).locator("tr:has(td)").evaluateAll((rs) => rs.flatMap((r, i) => (r.classList.contains("lit") ? [i] : []))), [k]);
      };
      await box.focus();
      await page.keyboard.press("ArrowDown");
      await walked(0);
      await page.keyboard.press("ArrowDown");
      await walked(1);
      await page.keyboard.press("End");
      await walked(rows.length - 1);
      await page.keyboard.press("Home");
      await walked(0);
      // Escape lets go: the ladder and the line go back to the clock's frame.
      await page.keyboard.press("Escape");
      assert.deepEqual([(await pointed(offsets).textContent()) ?? "", await ladder(offsets).getAttribute("aria-valuenow")], before, "Escape lets go");
    }
  });
});

test("the offsets block in each of the three units changes its note and its marked column, and keeps its 14 words", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { offsets }) => {
    assert.deepEqual(await menu(offsets).evaluate((s) => [...(s as HTMLSelectElement).options].map((o) => o.value)), ["utf16", "utf8", "code-point"]);
    LESSON.says("Choose another unit under **Count in** and run it again.");
    const notes = new Set<string>();
    let words: string[] | null = null;
    for (const [value, long, column] of [
      ["utf16", "UTF-16 units", 2],
      ["utf8", "UTF-8 bytes", 1],
      ["code-point", "code points", 3],
    ] as [string, string, number][]) {
      await menu(offsets).selectOption(value);
      await run(offsets);
      const said = await note(offsets);
      assert.match(said, new RegExp(`^The server answered in ${long}: 14 words in \\d+ ${long} of text \\(`));
      notes.add(said);
      const head = await offsetTable(offsets).locator("tr").first().locator("th").allTextContents();
      assert.equal(head[column], `${long} (from the server)`);
      assert.equal(await offsetTable(offsets).locator("th.asked").count(), 1, "one column marked");
      assert.equal(await offsetTable(offsets).locator("tr:has(td)").first().locator("td.asked").count(), 1);
      assert.equal(await offsetTable(offsets).locator("tr:has(td) td").nth(column - 1).getAttribute("class"), "cell asked");
      const rows = await htmlTable(offsetTable(offsets));
      assert.equal(rows.length, 14);
      if (words) assert.deepEqual(rows.map((r) => r[0]), words, "the same words");
      words = rows.map((r) => r[0]);
    }
    assert.equal(notes.size, 3, "a note line of its own for each unit");
  });
});

test("an empty box turns Run off in both blocks, and three lines work in the offsets block", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { views, offsets }) => {
    for (const block of [views, offsets]) {
      await boxes(block).fill("");
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
      assert.equal(await status(block).textContent(), "Write at least one line to run.");
      await boxes(block).fill("  \n ");
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true, "lines of spaces are empty");
      await block.locator("button.turbo-reset").click();
      assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
    }
    const three = ["Fogg paid £2,000.", "Kiouni 🐘 cost it.", "象を買った。"];
    await boxes(offsets).fill(three.join("\n"));
    await run(offsets);
    const rows = await htmlTable(offsetTable(offsets));
    assert.ok(rows.length >= 9, `${rows.length} words`);
    const text = three.join("\n");
    assert.match(await note(offsets), new RegExp(`in ${text.length} UTF-16 units of text \\(${new TextEncoder().encode(text).length} bytes, ${[...text].length} code points\\)\\.$`));
    assert.equal(await ladder(offsets).locator("g.cell").count(), [...text].length);
    const last = rows[rows.length - 1];
    assert.equal(last[0], "た");
  });
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px the lesson does not scroll sideways after both blocks have run, every control stays in its block, and a long word's card scrolls in the card (${colorScheme})`, async () => {
    await onLesson({ width: 390, height: 844, colorScheme, reducedMotion: "reduce" }, async (page, { views, offsets }) => {
      await run(views);
      await run(offsets);
      const [wide, window] = await widths(page);
      assert.ok(wide <= window, `the page is ${wide} px wide in a window of ${window} px`);
      assert.deepEqual(await outsideBlocks(page), []);
      // The tables are readable: each in a box of its own inside its block, which scrolls when the table is wider.
      for (const [block, table] of [
        [views, changeTable(views)],
        [views, wordTable(views)],
        [offsets, offsetTable(offsets)],
      ] as [Locator, Locator][]) {
        const box = await table.evaluate((t) => {
          const s = t.closest(".turbo-scroll") as HTMLElement | null;
          return s ? { left: s.getBoundingClientRect().left, right: s.getBoundingClientRect().right, fits: s.scrollWidth <= s.clientWidth + 1, scrolls: getComputedStyle(s).overflowX } : null;
        });
        if (!box) throw new Error("a table is not in a box that scrolls");
        const b = await block.boundingBox();
        if (!b) throw new Error("the block has no box");
        assert.ok(box.left >= b.x - 0.5 && box.right <= b.x + b.width + 0.5, "the table's box is inside its block");
        assert.ok(box.fits || box.scrolls === "auto" || box.scrolls === "scroll", "a wider table scrolls in its box");
        const size = await table.evaluate((t) => parseFloat(getComputedStyle(t).fontSize));
        assert.ok(size >= 11, `a table's text is ${size} px`);
      }
      if (SHOTS) for (const [part, block] of [["views", views], ["offsets", offsets]] as [string, Locator][]) await block.screenshot({ path: `${SHOTS}/learn-views-${part}-phone-${colorScheme}.png` });
      // A long word's card is wider than the card, and scrolls inside it.
      await boxes(views).fill("Phileas Fogg's Trans\\u{AD}continental\\u{AD}railway\\u{AD}timetable\\u{AD}companion was ready.");
      await run(views);
      await panel(views, "lower").focus();
      await page.keyboard.press("Home");
      await page.keyboard.press("ArrowRight");
      await page.keyboard.press("ArrowRight");
      assert.match((await reads(views).textContent()) ?? "", /^"Transcontinentalrailwaytimetablecompanion": /);
      const card = await views.locator(".vt-card .turbo-card-box").evaluate((c) => ({ scroll: c.scrollWidth, client: c.clientWidth, overflow: getComputedStyle(c).overflowX, right: c.getBoundingClientRect().right }));
      assert.ok(card.scroll > card.client, `the long word's card is ${card.scroll} px in a box of ${card.client} px`);
      assert.ok(card.overflow === "auto" || card.overflow === "scroll", `the card's box does not scroll: ${card.overflow}`);
      const [after, win] = await widths(page);
      assert.ok(after <= win, `with the long word the page is ${after} px wide in a window of ${win} px`);
      assert.deepEqual(await outsideBlocks(page), []);
    });
  });
}

/** What a reader sees of a panel's text, white space folded: its `innerText`. */
const seen = async (views: Locator, side: "upper" | "lower"): Promise<string> => ((await panel(views, side).evaluate((p) => (p as HTMLElement).innerText)) ?? "").replace(/\s+/g, " ").trim();
/** The lower panel's title and its count, and whether the count is hidden. */
async function lowerTitle(views: Locator): Promise<[string, string, boolean]> {
  const count = views.locator(".vt-lower .vt-head .vt-bytes");
  const hidden = (await count.getAttribute("aria-hidden")) === "true" && /(^| )vt-none( |$)/.test((await count.getAttribute("class")) ?? "");
  return [(await views.locator(".vt-lower .vt-name").textContent()) ?? "", hidden ? "" : ((await count.textContent()) ?? ""), hidden];
}
/** The lower panel's title, and its count when one is shown, on every frame of the views figure. */
async function titles(views: Locator): Promise<string[]> {
  const out: string[] = [];
  for (let n = 0; n < (await frameCount(views)); n++) {
    await seek(views, n);
    const [name, count] = await lowerTitle(views);
    out.push(count ? `${name} ${count}` : name);
  }
  return out;
}

test("the lower panel's title says whether the view is made yet: not made, being normalized, then the view with its bytes", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { views }) => {
    await run(views);
    const view = "The view the server read 201 bytes";
    assert.deepEqual(await titles(views), [...Array(2).fill("The view: not made yet"), ...Array(4).fill("Normalizing the text"), ...Array(5).fill(view)]);
    await seek(views, 0);
    assert.deepEqual(await lowerTitle(views), ["The view: not made yet", "", true], "no count is shown, and the hidden one is not read");
    // With the fold the capitals turn last, so the copy is becoming the view through frame 7.
    await menu(views).selectOption("yes");
    await run(views);
    assert.deepEqual(await titles(views), [...Array(2).fill("The view: not made yet"), ...Array(5).fill("Normalizing the text"), ...Array(5).fill(view)]);
    // With nothing to change, frame 2 already shows the view (capitals kept, or they would be changes).
    await menu(views).selectOption("no");
    await boxes(views).fill("Phileas Fogg left London on the second of October.");
    await run(views);
    const plain = await titles(views);
    assert.equal(plain[0], "The view: not made yet");
    assert.equal(plain[1], `The view the server read ${"Phileas Fogg left London on the second of October.".length} bytes`);
  });
});

test("each panel's text reads as that panel's text: the faces not shown are hidden, and the lower panel is empty and unreachable until the copy is made", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { views }) => {
    await run(views);
    const fold = (s: string): string => s.replace(/\s+/g, " ").trim();
    await seek(views, 0);
    await page.waitForTimeout(100);
    assert.equal(await seen(views, "upper"), fold(VIEW_TEXT), "frame 1: the text sent");
    assert.equal(await seen(views, "lower"), "", "frame 1: no view yet");
    assert.equal(await panel(views, "lower").getAttribute("aria-hidden"), "true");
    assert.equal(await panel(views, "lower").getAttribute("tabindex"), "-1");
    assert.equal(await views.locator(".vt-lower").getAttribute("aria-hidden"), null, "the section itself is never hidden");
    await seek(views, 1);
    await page.waitForTimeout(100);
    assert.ok((await seen(views, "upper")).startsWith("PasseSHYparSHYtout "), await seen(views, "upper"));
    assert.equal(await seen(views, "lower"), "");
    await seek(views, VIEW_FRAMES - 1);
    await page.waitForTimeout(100);
    assert.equal(await panel(views, "lower").getAttribute("aria-hidden"), "false");
    assert.equal(await panel(views, "lower").getAttribute("tabindex"), "0");
    // On every frame each mark shows one face, and the others are hidden from a screen reader.
    for (const n of [0, 1, 4, VIEW_FRAMES - 1]) {
      await seek(views, n);
      const wrong = await views.locator(".vt-pair .vt-mark").evaluateAll((ms) =>
        ms.flatMap((m) => [...m.querySelectorAll(":scope > .vt-face")].filter((f) => f.classList.contains((m as HTMLElement).dataset.face ?? "") === (f.getAttribute("aria-hidden") === "true")).map((f) => `${(m as HTMLElement).dataset.mark}: ${f.className}`)),
      );
      assert.deepEqual(wrong, [], `frame ${n + 1}: faces hidden when shown or read when not`);
    }
    // The 9½ sample: 9½ above, 91⁄2 below, as the panels read.
    await boxes(views).fill("The Mongolia made 9½ knots.");
    await run(views);
    await page.waitForTimeout(100);
    assert.equal(await seen(views, "upper"), "The Mongolia made 9½ knots.");
    assert.equal(await seen(views, "lower"), "The Mongolia made 91\u20442 knots.");
  });
});

test("the frames name the compatibility characters and the letter with their numbers, the fold's capitals come last, and the 9½ sample says what it became", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { views, offsets }) => {
    await run(views);
    let said = await narrations(views);
    assert.equal(said[5], '3 compatibility characters were replaced with plain characters: "ﬁ" (U+FB01) with "fi" and "８０" (U+FF18 U+FF10) with "80".');
    assert.equal(said[6], '1 letter that was sent as two characters, a letter and its accent, became one: "é" (U+00E9).');
    await menu(views).selectOption("yes");
    await run(views);
    said = await narrations(views);
    assert.equal(said.length, FOLDED_FRAMES);
    assert.equal(said[7], "5 capital letters became small letters. The second step, turbo:normalize:case-fold, made them from the normalized copy.");
    assert.match(said[3], /soft hyphen/, "the first step's kinds come first");
    await menu(views).selectOption("no");
    await boxes(views).fill("The Mongolia made 9½ knots.");
    await run(views);
    said = await narrations(views);
    assert.equal(said[3], '1 compatibility character was replaced with plain characters: "½" (U+00BD) with "1⁄2" (U+0031 U+2044 U+0032).');
    await run(offsets);
    const last = await narrations(offsets);
    assert.equal(last[last.length - 1], "Choose another unit under Count in and run it again. The words stay where they are, and only their offsets change.");
    LESSON.says("Choose another unit under **Count in** and run it again.");
  });
});

test("the arrow keys walk the 36 words and the 4 no-break spaces that lie in no word, in text order", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { views }) => {
    await run(views);
    await panel(views, "lower").focus();
    await page.keyboard.press("Home");
    const stops = [(await reads(views).textContent()) ?? ""];
    for (let i = 0; i < 60; i++) {
      await page.keyboard.press("ArrowRight");
      const now = (await reads(views).textContent()) ?? "";
      if (now === stops[stops.length - 1]) break;
      stops.push(now);
    }
    assert.equal(stops.length, 40, "36 words and 4 no-break spaces");
    assert.equal(stops.filter((s) => s.startsWith("A no-break space (U+00A0) at ")).length, 4);
    // Home is "Passepartout"; "Mr" is the seventh stop, and the no-break space after it the eighth.
    assert.ok(stops[6].startsWith('"Mr": '), stops[6]);
    assert.ok(stops[7].startsWith("A no-break space (U+00A0) at "), `the eighth stop: ${stops[7]}`);
    assert.ok(stops[8].startsWith('"Fogg": '), stops[8]);
    await page.keyboard.press("End");
    assert.equal(await reads(views).textContent(), stops[stops.length - 1]);
  });
});

test("the card names the characters a change touches by their numbers, and its context cells carry no number and no bytes", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { views }) => {
    await run(views);
    const rows = await htmlTable(wordTable(views));
    await wordTable(views).locator("tbody tr").nth(rows.findIndex((r) => r[0] === "filled")).hover();
    assert.match((await reads(views).textContent()) ?? "", /"ﬁ" \(U\+FB01\) became "fi"/);
    const context = views.locator(".turbo-card-svg .cell.context");
    assert.ok((await context.count()) > 0, "the card draws the word's neighbours as context");
    assert.equal(await views.locator(".turbo-card-svg .cell.context .code, .turbo-card-svg .cell.context .pip").count(), 0);
    await page.mouse.move(2, 2);
    const marks = views.locator(".vt-upper .vt-mark");
    await marks.nth(await marks.evaluateAll((ms) => ms.findIndex((m) => !m.closest(".vt-word")))).hover();
    assert.match((await reads(views).textContent()) ?? "", /^A no-break space \(U\+00A0\) /);
    await page.mouse.move(2, 2);
    // Plain ASCII is named without numbers.
    await menu(views).selectOption("yes");
    await run(views);
    const folded = await htmlTable(wordTable(views));
    await wordTable(views).locator("tbody tr").nth(folded.findIndex((r) => r[0] === "mr")).hover();
    assert.match((await reads(views).textContent()) ?? "", /"M" became "m"/);
  });
});

test("a long paste: the tables stop at 60 rows and say how many more, and a 60-line text keeps the stage under two screens with no sideways scroll", async () => {
  await onLesson({ width: 1280, height: 800, reducedMotion: "reduce" }, async (page, { views }) => {
    await boxes(views).fill(Array(100).fill("ab\\u{AD}cd").join(" "));
    await run(views);
    assert.equal(await changeTable(views).locator("tbody tr:not(.vt-more)").count(), 60);
    assert.equal(await changeTable(views).locator("tr.vt-more > td").textContent(), "and 40 more changes");
    assert.equal(await changeTable(views).locator("tr.vt-more > td").getAttribute("colspan"), "6");
    assert.equal(await wordTable(views).locator("tbody tr:not(.vt-more)").count(), 60);
    assert.equal(await wordTable(views).locator("tr.vt-more > td").textContent(), "and 40 more words");
    assert.equal(await wordTable(views).locator("tr.vt-more > td").getAttribute("colspan"), "4");
    await boxes(views).fill(Array(60).fill(LESSON.runs[0].lines.get("text")?.[0] ?? "").join("\n"));
    await run(views);
    const box = await stage(views).boundingBox();
    if (!box) throw new Error("the stage has no box");
    assert.ok(box.height < 2 * 800, `the stage is ${Math.round(box.height)} px high for a 60-line text`);
    for (const side of ["upper", "lower"] as const) {
      const scrolls = await panel(views, side).evaluate((p) => p.scrollHeight > p.clientHeight + 1 && ["auto", "scroll"].includes(getComputedStyle(p).overflowY));
      assert.ok(scrolls, `the ${side} panel scrolls inside itself`);
    }
    const [wide, win] = await widths(page);
    assert.ok(wide <= win, `the page is ${wide} px wide in a window of ${win} px`);
  });
});

test("the ladder's value text is its reading line", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { offsets }) => {
    await run(offsets);
    const slider = offsets.locator("svg.turbo-ladder[role=slider]");
    await slider.focus();
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowRight");
    const want = `Before "o": ${placeSays(OFFSET_TEXT, 1)}. "Fogg": bytes 0 to 4, UTF-16 units 0 to 4, code points 0 to 4.`;
    assert.equal(await slider.getAttribute("aria-valuetext"), want);
    assert.equal(await pointed(offsets).textContent(), want);
    await page.keyboard.press("End");
    assert.equal(await slider.getAttribute("aria-valuetext"), await pointed(offsets).textContent());
  });
});

test("the changes table and the words table are each one Tab stop whose arrow keys, Home and End light the row walked to and read it as pointing at it does, and Escape gives back the idle line", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { views }) => {
    await run(views);
    for (const [name, label, table] of [
      ["changes", "The changes, one per row", changeTable(views)],
      ["words", "The words, one per row", wordTable(views)],
    ] as [string, string, Locator][]) {
      const box = views.locator(`div.turbo-scroll[aria-label="${label}"]`);
      assert.equal(await box.count(), 1, `one box for the ${name} table`);
      assert.equal(await box.locator("table").evaluate((t, other) => t === other, await table.elementHandle()), true, `the ${name} box holds the ${name} table`);
      await oneTableStop(page, box, name);
      await walkTable(page, box, table.locator("tbody tr:not(.vt-more)"), reads(views), name);
      await pictureLeft(page, views.locator(".vt-text").first(), box, table.locator("tbody tr:not(.vt-more)"), reads(views), name);
      assert.equal(await reads(views).textContent(), IDLE, `Escape on the ${name} table gives back the idle line`);
    }
  });
});

test("a long paste: End on each table walks to its last row of data, never to the row that says how many more", async () => {
  await onLesson({ width: 1280, height: 800, reducedMotion: "reduce" }, async (page, { views }) => {
    await boxes(views).fill(Array(100).fill("ab\\u{AD}cd").join(" "));
    await run(views);
    for (const [label, table] of [
      ["The changes, one per row", changeTable(views)],
      ["The words, one per row", wordTable(views)],
    ] as [string, Locator][]) {
      const box = views.locator(`div.turbo-scroll[aria-label="${label}"]`);
      await box.focus();
      await page.keyboard.press("End");
      assert.deepEqual(await litRows(table.locator("tbody tr:not(.vt-more)")), [59], `End on "${label}" lights the 60th row`);
      assert.equal(await table.locator("tr.vt-more.lit").count(), 0, `the row that says how many more is never lit ("${label}")`);
      assert.notEqual(await reads(views).textContent(), IDLE);
      await page.keyboard.press("ArrowDown");
      assert.deepEqual(await litRows(table.locator("tbody tr:not(.vt-more)")), [59], `ArrowDown on the last row of "${label}" stays there`);
      await page.keyboard.press("Escape");
    }
  });
});

test("with the pointer resting on the ladder, the page scrolled under it by the wheel does not move the cursor, and a real move does", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { offsets }) => {
    await run(offsets);
    const cells = ladder(offsets).locator("g.cell");
    const centre = async (i: number): Promise<[number, number]> => {
      const b = await cells.nth(i).boundingBox();
      if (!b) throw new Error(`cell ${i} has no box`);
      return [b.x + b.width / 2, b.y + b.height / 2];
    };
    await ladder(offsets).scrollIntoViewIfNeeded();
    await scrolled(page);
    const [x, y] = await centre(3);
    await page.mouse.move(x, y, { steps: 3 });
    assert.equal(await ladder(offsets).getAttribute("aria-valuenow"), "3", "a real move onto cell 4 sets the cursor there");
    await ladder(offsets).focus();
    await page.keyboard.press("Home");
    assert.equal(await ladder(offsets).getAttribute("aria-valuenow"), "0");
    for (const dy of [6, -6, 6, -6]) {
      const before = await page.evaluate(() => scrollY);
      await page.mouse.wheel(0, dy);
      await page.waitForFunction((b) => scrollY !== b, before);
      // The browser points again at what is under the pointer a moment after the scroll.
      await page.waitForTimeout(300);
      assert.equal(await ladder(offsets).getAttribute("aria-valuenow"), "0", `the page scrolled ${dy} px under the resting pointer moves no cursor`);
    }
    const [x2, y2] = await centre(6);
    await page.mouse.move(x2, y2, { steps: 3 });
    assert.equal(await ladder(offsets).getAttribute("aria-valuenow"), "6", "a real move onto cell 7 sets the cursor there");
  });
});

test("the view of 9½ is drawn as three characters, 91⁄2, not as the fraction the font would make of it", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { views }) => {
    await boxes(views).fill("The Mongolia made 9½ knots.");
    await run(views);
    await page.waitForTimeout(100);
    assert.match(await panel(views, "lower").evaluate((p) => getComputedStyle(p).fontFeatureSettings), /"frac" 0/);
    /**
     * The drawn width of the word of a panel that reads `text`, and the
     * width of the same characters drawn each in a box of its own beside
     * the word, where no font feature can join them into one glyph.
     */
    const widths = (side: "upper" | "lower", text: string): Promise<[number, number]> =>
      panel(views, side).evaluate((p, t) => {
        const w = [...p.querySelectorAll<HTMLElement>(".vt-word")].find((x) => x.innerText.replace(/\s+/g, "") === t);
        if (!w?.parentElement) return [-1, -1];
        const r = document.createRange();
        r.selectNodeContents(w);
        const drawn = r.getBoundingClientRect().width;
        const apart = document.createElement("span");
        for (const ch of t) {
          const one = document.createElement("span");
          one.style.display = "inline-block";
          one.textContent = ch;
          apart.append(one);
        }
        w.parentElement.insertBefore(apart, w);
        const alone = apart.getBoundingClientRect().width;
        apart.remove();
        return [drawn, alone];
      }, text);
    const [[upper], [lower, alone]] = [await widths("upper", "9½"), await widths("lower", "91\u20442")];
    assert.ok(upper > 0 && lower > 0, `the words are drawn: 9½ ${upper} px, 91⁄2 ${lower} px`);
    // Four characters side by side: as wide as each drawn alone, and well wider than 9½.
    assert.ok(Math.abs(lower - alone) <= 1, `91⁄2 in the view is ${lower.toFixed(1)} px wide, its four characters each alone ${alone.toFixed(1)} px`);
    assert.ok(lower >= 1.25 * upper, `91⁄2 in the view is ${lower.toFixed(1)} px wide, 9½ in the text sent ${upper.toFixed(1)} px`);
  });
});

test("at 390 by 844 every tick number of the ladder is inside the picture", async () => {
  await onLesson({ width: 390, height: 844, reducedMotion: "reduce" }, async (_page, { offsets }) => {
    await run(offsets);
    const out = await ladder(offsets).evaluate((svg) => {
      const s = svg.getBoundingClientRect();
      return [...svg.querySelectorAll("text.num")].flatMap((t) => {
        const b = t.getBoundingClientRect();
        return b.left < s.left - 0.5 || b.right > s.right + 0.5 || b.top < s.top - 0.5 || b.bottom > s.bottom + 0.5 ? [`"${t.textContent}" from ${(b.left - s.left).toFixed(1)} to ${(b.right - s.left).toFixed(1)} px in a picture ${s.width.toFixed(1)} px wide`] : [];
      });
    });
    assert.ok((await ladder(offsets).locator("text.num").count()) > 0, "the ladder has tick numbers");
    assert.deepEqual(out, []);
  });
});
