// The second block of the lesson "Normalization in depth", `run pairs`,
// in a real browser against the runner's own server
// (scripts/e2e-web.sh). Its steps need no model, so nothing here is
// skipped. learn-normalization.test.ts holds the page and the first
// block.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import {
  boxes,
  calls,
  clockButton,
  counter,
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
  seek,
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
const LINES = LESSON.runs[1].lines.get("pair") ?? [];
const PAIRS = LINES.map((l) => l.split(" | ").map(read) as [string, string]);
const STEPS = LESSON.runs[1].lines.get("step") ?? [];
const VIEWS = ["as sent", ...STEPS.map((s) => s.split(":").pop() ?? s)];
/** The rows the pairs program prints in the lesson: the lengths, since when the pair is equal, the pair. */
const PRINTED = LESSON.fences("Optional: run it from a terminal", "text")[1].split("\n\n")[1].trim().split("\n").slice(1).map((r) => r.trim().split(/\s{2,}/));
const IDLE = "Point at a pair to read where its two words differ.";
const enc = new TextEncoder();
const bytes = (s: string): number => enc.encode(s).length;

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onPairs(o: Opened, body: (page: Page, pairs: Locator) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find: Find = await openLesson(page, BASE, PATH, 2);
    await body(page, find("pairs"));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
const STILL: Opened = { width: 1280, height: 900, reducedMotion: "reduce" };

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const reads = (block: Locator): Locator => block.locator(".vt-reads-box > p.vt-reads");
const line = async (block: Locator): Promise<string> => (await reads(block).textContent()) ?? "";
const panel = (block: Locator): Locator => block.locator(".np-panel");
const rows = (block: Locator): Locator => block.locator("ul.np-pairs > li.np-pair");
const stops = (block: Locator): Locator => block.locator(".nz-rail > button[role=tab]");
const tableBox = (block: Locator): Locator => block.locator('div.turbo-scroll[aria-label="The pairs, one per row"]');
const bodyRows = (block: Locator): Locator => tableBox(block).locator("tbody tr");

/** One pair as a frame draws it: its two words, their lengths, what stands beside it, and whether its boxes are joined. */
interface Drawn {
  words: [string, string];
  bytes: [string, string];
  when: string;
  equal: boolean;
  never: boolean;
}

function drawn(block: Locator): Promise<Drawn[]> {
  return rows(block).evaluateAll((all) =>
    all.map((r) => {
      const of = (cls: string): string[] => [...r.querySelectorAll(cls)].map((e) => e.textContent ?? "");
      return { words: of(".np-face:not(.out)") as [string, string], bytes: of(".np-bytes") as [string, string], when: of(".np-when")[0], equal: r.classList.contains("equal"), never: r.classList.contains("never") };
    }),
  );
}

test("the block's boxes hold the lesson's eight pairs and three steps, and Run answers with four frames and how many pairs are equal", async () => {
  await onPairs({ width: 1280, height: 900 }, async (_page, pairs) => {
    assert.equal(LINES.length, 8);
    assert.deepEqual(STEPS, ["turbo:normalize:nfc", "turbo:normalize:nfkc", "turbo:normalize:case-fold"]);
    assert.equal(await boxes(pairs).count(), 2);
    assert.equal(await boxes(pairs).nth(0).inputValue(), LINES.join("\n"));
    assert.equal(await boxes(pairs).nth(1).inputValue(), STEPS.join("\n"));
    await run(pairs);
    assert.equal(await note(pairs), "The server answered: 5 of the 8 pairs are equal after the last step.");
    assert.equal(await frameCount(pairs), VIEWS.length);
    assert.equal(await counter(pairs).textContent(), "Frame 1 of 4");
    assert.equal(await clockButton(pairs, "play").textContent(), "Pause", "it plays after Run");
    assert.equal(await ticked(pairs, "Frame 1 of 4", 20000), "Frame 2 of 4");
  });
});

test("each frame shows the words as the step left them, their lengths and which pairs are equal, as the lesson's printed table has it", async () => {
  await onPairs(STILL, async (_page, pairs) => {
    await run(pairs);
    const since = PRINTED.map((r) => r[1]);
    assert.deepEqual(PRINTED.map((r) => r[0]), PAIRS.map(([a, b]) => `${bytes(a)} and ${bytes(b)}`));
    for (let k = 0; k < VIEWS.length; k++) {
      await seek(pairs, k);
      const now = await drawn(pairs);
      now.forEach((d, i) => {
        const from = VIEWS.indexOf(since[i]);
        const equal = from >= 0 && from <= k;
        assert.equal(d.equal, equal, `${PAIRS[i].join(" and ")} after ${VIEWS[k]}`);
        assert.equal(d.words[0] === d.words[1], equal, "equal means the same characters");
        assert.deepEqual(d.bytes, d.words.map((w) => `${bytes(w)} bytes`));
        assert.equal(d.when, equal ? `equal since ${since[i]}` : k === VIEWS.length - 1 ? "never equal" : "different");
        assert.equal(d.never, !equal && k === VIEWS.length - 1);
      });
      if (k === 0) assert.deepEqual(now.map((d) => d.words), PAIRS, "the words as sent");
    }
    const last = await drawn(pairs);
    assert.deepEqual(last.map((d) => d.words[0]), ["vi\u1ec7t nam", "80\u65e5\u9593", "102", "strasse", "\u03c6\u03c9\u03c3", "i\u0307stanbul", "r\u00e9sum\u00e9", "l\u2019inde"]);
  });
});

test("the sentences over the picture say which pairs each step makes equal, and are a status", async () => {
  await onPairs(STILL, async (_page, pairs) => {
    await run(pairs);
    const quoted = (i: number): string => `"${PAIRS[i][0]}" and "${PAIRS[i][1]}"`;
    assert.deepEqual(await narrations(pairs), [
      `These are the 8 pairs as you sent them. No pair has the same bytes on both sides. "${PAIRS[0][0]}" looks the same twice, but it is 10 bytes on the left and 12 on the right.`,
      `The step nfc makes 1 pair equal: ${quoted(0)}. That makes 1 of 8.`,
      `The step nfkc makes 2 more pairs equal: ${quoted(1)}, then ${quoted(2)}. That makes 3 of 8.`,
      `The step case-fold makes 2 more pairs equal: ${quoted(3)}, then ${quoted(4)}. That makes 5 of 8. The other 3 pairs stay different.`,
    ]);
    assert.equal(await narration(pairs).count(), 1);
  });
});

test("the two boxes of an equal pair stand together with the sign on their seam, those of another pair stand apart, and the rows line up (wide and on a phone)", async () => {
  for (const [width, height] of [[1280, 900], [390, 844]]) {
    await onPairs({ width, height, reducedMotion: "reduce" }, async (_page, pairs) => {
      await run(pairs);
      const got = await rows(pairs).evaluateAll((all) =>
        all.map((r) => {
          const box = (s: string): { left: number; right: number; top: number; bottom: number } => {
            const { left, right, top, bottom } = r.querySelector(s)!.getBoundingClientRect();
            return { left, right, top, bottom };
          };
          return { equal: r.classList.contains("equal"), a: box(".np-a"), b: box(".np-b"), sign: box(".np-sign"), faces: [box(".np-a .np-face"), box(".np-b .np-face")], when: box(".np-when") };
        }),
      );
      const [first, last] = [got.find((r) => r.equal)!, got.find((r) => !r.equal)!];
      for (const [i, r] of got.entries()) {
        const gap = r.b.left - r.a.right;
        if (r.equal) assert.ok(Math.abs(gap) < 1.5, `${width} px, pair ${i + 1}: its boxes are ${gap} px apart`);
        else assert.ok(gap > 20, `${width} px, pair ${i + 1}: its boxes are ${gap} px apart`);
        const seam = (r.a.right + r.b.left) / 2;
        assert.ok(Math.abs((r.sign.left + r.sign.right) / 2 - seam) < 1.5, `${width} px, pair ${i + 1}: the sign is on the seam`);
        // A box starts where the others of its kind do.
        const like = r.equal ? first : last;
        assert.ok(Math.abs(r.a.left - like.a.left) < 1 && Math.abs(r.b.right - like.b.right) < 1 && Math.abs(r.when.left - like.when.left) < 1, `${width} px, pair ${i + 1} lines up`);
        // The sign, a circle that fills 22 of the 24 parts of its box, covers no word.
        const [x, y, radius] = [seam, (r.sign.top + r.sign.bottom) / 2, ((r.sign.right - r.sign.left) * 11) / 24];
        for (const f of r.faces) {
          const away = Math.hypot(Math.max(f.left - x, 0, x - f.right), Math.max(f.top - y, 0, y - f.bottom));
          assert.ok(away >= radius - 0.5, `${width} px, pair ${i + 1}: the sign, ${radius} px round, is ${away} px from the word`);
        }
      }
    });
  }
});

test("from frame to frame nothing in the picture moves up or down wide and on a phone", async () => {
  for (const width of [1280, 390]) {
    await onPairs({ width, height: 900, reducedMotion: "reduce" }, async (_page, pairs) => {
      await run(pairs);
      const tops: number[][] = [];
      for (let k = 0; k < (await frameCount(pairs)); k++) {
        await seek(pairs, k);
        tops.push(await pairs.locator(".turbo-stage").first().evaluate((s) => [...s.querySelectorAll(".np-pair, .turbo-clock")].map((e) => Math.round(e.getBoundingClientRect().top - s.getBoundingClientRect().top))));
      }
      for (const [k, t] of tops.entries()) assert.deepEqual(t, tops[0], `${width} px, frame ${k + 1}: the rows and the clock are where frame 1 has them`);
    });
  }
});

test("the rail has a stop for each view with how many pairs are equal, and a click or an arrow key shows the view", async () => {
  await onPairs(STILL, async (page, pairs) => {
    await run(pairs);
    assert.deepEqual(await stops(pairs).locator(".nz-name").allTextContents(), VIEWS);
    assert.deepEqual(await stops(pairs).locator(".nz-size").allTextContents(), ["0 of 8 equal", "1 of 8 equal", "3 of 8 equal", "5 of 8 equal"]);
    assert.equal(await tabStops(pairs.locator(".nz-rail")), 1);
    for (let k = 0; k < VIEWS.length; k++) {
      await stops(pairs).nth(k).click();
      assert.equal(await counter(pairs).textContent(), `Frame ${k + 1} of 4`);
      assert.equal(await panel(pairs).getAttribute("aria-labelledby"), await stops(pairs).nth(k).getAttribute("id"));
    }
    await page.keyboard.press("ArrowLeft");
    assert.equal(await counter(pairs).textContent(), "Frame 3 of 4");
    await page.keyboard.press("Home");
    assert.equal(await counter(pairs).textContent(), "Frame 1 of 4");
  });
});

test("the table has the length of both words in every view, since when they are equal, and the counts under it", async () => {
  await onPairs(STILL, async (_page, pairs) => {
    await run(pairs);
    const table = tableBox(pairs).locator("table");
    assert.deepEqual(await table.locator("thead th").allTextContents(), ["left", "right", ...VIEWS, "equal since"]);
    const all = await htmlTable(table);
    assert.deepEqual(all.slice(0, 8).map((r) => [r[0], r[1]]), PAIRS);
    assert.deepEqual(all.slice(0, 8).map((r) => [r[2], r[r.length - 1]]), PRINTED.map((r) => [r[0], r[1]]));
    assert.deepEqual(all[5].slice(2), ["9 and 8", "9 and 8", "9 and 8", "10 and 8", "never"], "with the combining dot the word is one byte longer after the last step");
    assert.deepEqual(all[2].slice(2), ["4 and 3", "4 and 3", "both 3", "both 3", "nfkc"]);
    assert.deepEqual(all[8], ["equal", "", "0 of 8", "1 of 8", "3 of 8", "5 of 8", ""]);
    // The cells of the view that is drawn are marked where the pair is equal.
    await seek(pairs, 2);
    const marked = await bodyRows(pairs).evaluateAll((trs) => trs.map((tr) => [...tr.children].flatMap((td, k) => (td.classList.contains("nz-now") ? [k] : []))));
    assert.deepEqual(marked, [[4], [4], [4], [], [], [], [], []]);
  });
});

test("the pairs are one Tab stop whose arrow keys go from pair to pair, and the line under the picture says where the two words differ", async () => {
  await onPairs(STILL, async (page, pairs) => {
    await run(pairs);
    assert.equal(await tabStops(panel(pairs)), 1);
    assert.equal(await line(pairs), IDLE);
    await panel(pairs).focus();
    const said: string[] = [];
    for (let i = 0; i < 8; i++) {
      await page.keyboard.press(i % 2 ? "ArrowRight" : "ArrowDown");
      said.push(await line(pairs));
      assert.deepEqual(await rows(pairs).evaluateAll((all) => all.flatMap((r, k) => (r.classList.contains("lit") ? [k] : []))), [i]);
    }
    assert.deepEqual(said, [
      'Both are "vi\u1ec7t nam" in this view, 10 bytes long. nfc made them equal.',
      'Both are "80\u65e5\u9593" in this view, 8 bytes long. nfkc made them equal.',
      'Both are "102" in this view, 3 bytes long. nfkc made them equal.',
      'Both are "strasse" in this view, 7 bytes long. case-fold made them equal.',
      'Both are "\u03c6\u03c9\u03c3" in this view, 6 bytes long. case-fold made them equal.',
      "10 bytes on the left, 8 on the right. The left has a combining dot above (U+0307) that the right doesn't have.",
      '8 bytes on the left, 6 on the right. The left has "\u00e9" (U+00E9) where the right has "e" (U+0065).',
      '8 bytes on the left, 6 on the right. The left has "\u2019" (U+2019) where the right has "\'" (U+0027).',
    ]);
    await page.keyboard.press("ArrowDown");
    assert.equal(await line(pairs), said[7], "the last pair is the end");
    await page.keyboard.press("ArrowUp");
    assert.equal(await line(pairs), said[6]);
    await page.keyboard.press("Home");
    assert.equal(await line(pairs), said[0]);
    // What is chosen stays read when the frame changes.
    await seek(pairs, 0);
    assert.equal(await line(pairs), '10 bytes on the left, 12 on the right. The left has "\u1ec7" (U+1EC7) where the right has "e\u0323\u0302" (U+0065 U+0323 U+0302).');
    await panel(pairs).focus();
    await page.keyboard.press("Escape");
    assert.equal(await line(pairs), IDLE);
    // Pointing reads the same as the keys, on the pair and on its row in the table.
    await seek(pairs, 3);
    for (const i of [0, 5, 7]) {
      await rows(pairs).nth(i).hover();
      assert.equal(await line(pairs), said[i]);
      await page.mouse.move(1, 1);
      assert.equal(await line(pairs), IDLE);
      await bodyRows(pairs).nth(i).hover();
      assert.equal(await line(pairs), said[i]);
      await page.mouse.move(1, 1);
    }
    await oneTableStop(page, tableBox(pairs), "pairs");
    await walkTable(page, tableBox(pairs), bodyRows(pairs), reads(pairs), "pairs");
  });
});

test("Run sends all the words in one call with a bar between them, and the words stay apart whatever the steps do with spaces and line breaks", async () => {
  await onPairs(STILL, async (page, pairs) => {
    const sent = calls(page, METHOD);
    await run(pairs);
    assert.equal(sent.count(), 1);
    const request = fromBinary(AnalyzePipelineRequestSchema, message(sent.bodies[0], true));
    assert.equal(request.text, PAIRS.flat().join(" | "));
    assert.deepEqual(request.steps, STEPS);
    for (const steps of [["turbo:normalize", "turbo:normalize:whitespace", "turbo:normalize:case-fold"], ["turbo:normalize:whitespace", "turbo:normalize:whitespace", "turbo:normalize"]]) {
      await boxes(pairs).nth(1).fill(steps.join("\n"));
      await run(pairs);
      assert.equal((await drawn(pairs)).length, 8, steps.join(", "));
      assert.equal(await frameCount(pairs), 4);
    }
    // With the last of those chains, only what NFKC makes equal is.
    assert.equal(await note(pairs), "The server answered: 3 of the 8 pairs are equal after the last step.");
  });
});

test("what is not a pair, too many pairs and a step that does not normalize are refused before anything is sent, and one pair is spoken of as one", async () => {
  await onPairs(STILL, async (page, pairs) => {
    const sent = calls(page, METHOD);
    const refused = async (lines: string[], steps = STEPS): Promise<string> => {
      await boxes(pairs).nth(0).fill(lines.join("\n"));
      await boxes(pairs).nth(1).fill(steps.join("\n"));
      await press(pairs);
      return (await status(pairs).textContent()) ?? "";
    };
    assert.match(await refused(["Aden", "Aden | Bombay"]), /^This block could not make its call, and nothing was sent: "Aden" is not a pair: write two words with one \| between them$/);
    assert.match(await refused(["Aden | Suez | Bombay"]), /is not a pair/);
    assert.match(await refused(["Aden | "]), /is not a pair/);
    assert.match(await refused(["A\\u{A}den | Aden"]), /has a line break in it, and a word must stay on one line/);
    for (const bar of ["A\\u{7C}den | Aden", "A\uff5cden | Aden"]) assert.match(await refused([bar]), /has a bar in one of its words, and a bar is what stands between two words$/);
    assert.match(await refused([`${"a".repeat(41)} | a`]), /has 41 characters, and this block draws at most 40/);
    assert.match(await refused(Array.from({ length: 21 }, (_, i) => `a${i} | A${i}`)), /there are 21 pairs, and a run takes at most 20/);
    assert.match(await refused(["a | A"], ["turbo-geo:names"]), /"turbo-geo:names" is not a normalization step\. Their names start with turbo:normalize/);
    assert.equal(sent.count(), 0);
    await boxes(pairs).nth(1).fill("turbo:normalize:case-fold");
    await run(pairs);
    assert.equal(await note(pairs), "The server answered: the pair is equal after the last step.");
    assert.deepEqual(await narrations(pairs), ["This is the pair as you sent it. The two sides have different bytes.", 'The step case-fold makes 1 pair equal: "a" and "A". That makes 1 of 1.']);
    // The lesson's own pairs come back.
    for (let k = 0; k < 2; k++) await resets(pairs).nth(k).click();
    await run(pairs);
    assert.equal((await drawn(pairs)).length, 8);
  });
});

test("with motion the words turn over first and then the equal boxes slide together", async () => {
  await onPairs({ width: 1280, height: 900 }, async (page, pairs) => {
    await run(pairs);
    await clockButton(pairs, "play").click();
    await seek(pairs, 1);
    await clockButton(pairs, "step").click();
    let now = await drawn(pairs);
    assert.deepEqual(now[1].words, ["80\u65e5\u9593", "80\u65e5\u9593"], "the new words are there at once");
    assert.equal(now[1].equal, false, "and the boxes still apart");
    await page.waitForTimeout(1800);
    now = await drawn(pairs);
    assert.equal(now[1].equal, true);
    assert.equal(await pairs.locator(".np-face.out").count(), 0, "no old word stays");
  });
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px the page does not scroll sideways after Run, every control is in its block and the table scrolls in its own box; at 1280 px it fits (${colorScheme})`, async () => {
    await onPairs({ width: 390, height: 844, colorScheme, reducedMotion: "reduce" }, async (page, pairs) => {
      await run(pairs);
      const [wide, window] = await widths(page);
      assert.ok(wide <= window, `the page is ${wide} px wide in a window of ${window} px`);
      assert.deepEqual(await outsideBlocks(page), []);
      if (SHOTS) await pairs.screenshot({ path: `${SHOTS}/learn-pairs-phone-${colorScheme}.png` });
    });
    await onPairs({ width: 1280, height: 800, colorScheme, reducedMotion: "reduce" }, async (_page, pairs) => {
      await run(pairs);
      const [wide, room] = await tableBox(pairs).evaluate((s) => [s.scrollWidth, s.clientWidth]);
      assert.ok(wide <= room + 1, `the table is ${wide} px wide in a box of ${room} px`);
    });
  });
}
