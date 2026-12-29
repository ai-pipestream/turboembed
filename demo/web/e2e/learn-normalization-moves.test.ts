// The figures of the lesson "Normalization in depth" while they move,
// and with texts of the reader's own: what a step takes away fades,
// nothing is blank after a jump, a phone and a long text keep the
// picture in its room, and the text that is sent is the text in the box.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Locator, type Page } from "playwright";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import { boxes, calls, clockButton, counter, frameCount, message, open, openLesson, run, seek, shownCommand, widths, type Opened } from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const PATH = "/learn/text/normalization";
const METHOD = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";
const STILL: Opened = { width: 1280, height: 900, reducedMotion: "reduce" };

async function onLesson(o: Opened, body: (page: Page, block: (name: string) => Locator) => Promise<void>): Promise<void> {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    await body(page, await openLesson(page, BASE, PATH, 2));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** The texts of the characters or words `sel` finds that are drawn stronger, or weaker, than half. */
const drawn = (block: Locator, sel: string, how: "strong" | "weak"): Promise<string[]> =>
  block.locator(sel).evaluateAll((all, how) => all.filter((e) => !e.closest(".nz-probe") && Number(getComputedStyle(e).opacity) > 0.5 === (how === "strong")).map((e) => e.textContent ?? ""), how);
const line = async (block: Locator): Promise<string> => (await block.locator(".vt-reads-box > p.vt-reads").textContent()) ?? "";

for (const [name, face, last] of [["normalize", ".nz-face", 6], ["pairs", ".np-face", 3]] as const) {
  test(`what a step takes away fades before anything moves over it, and after a jump nothing is blank (${name})`, async () => {
    await onLesson({ width: 1280, height: 900 }, async (page, find) => {
      const block = find(name);
      await run(block);
      await clockButton(block, "play").click();
      await seek(block, 0);
      for (let k = 1; k <= last; k++) {
        await clockButton(block, "step").click();
        await page.waitForTimeout(700);
        assert.deepEqual(await drawn(block, `${face}.out`, "strong"), [], `on the way to frame ${k + 1}`);
        await page.waitForTimeout(1300);
      }
      const jumps: [string, () => Promise<void>][] = [
        ["a click on the first stop", () => block.locator(".nz-rail > button[role=tab]").first().click()],
        ["Back", () => clockButton(block, "back").click()],
        ["a new width", () => page.setViewportSize({ width: 900, height: 900 })],
      ];
      for (const [what, jump] of jumps) {
        await seek(block, last - 1);
        await page.waitForTimeout(200);
        await clockButton(block, "step").click();
        await page.waitForTimeout(2000);
        await jump();
        for (const ms of [40, 120, 200]) {
          await page.waitForTimeout(ms);
          assert.deepEqual(await drawn(block, `${face}:not(.out)`, "weak"), [], `after ${what}, frame ${await counter(block).textContent()}`);
        }
        await page.waitForTimeout(600);
      }
    });
  });
}

test("on a narrow phone the rail's names stand clear of each other, and a long run of spaces stays in the sheet", async () => {
  await onLesson({ width: 360, height: 780, reducedMotion: "reduce" }, async (page, find) => {
    const block = find("normalize");
    await run(block);
    await seek(block, 5);
    const names = await block.locator(".nz-stop .nz-name").evaluateAll((all) => all.map((e) => e.getBoundingClientRect()).map((r) => [r.left, r.right]));
    for (let k = 1; k < names.length; k++) assert.ok(names[k][0] >= names[k - 1][1], `name ${k + 1} is clear of the one before it: ${names[k - 1]} and ${names[k]}`);
    await boxes(block).nth(0).fill(`Suez a Londres.${" ".repeat(60)}Rowan`);
    await run(block);
    for (let k = 0; k < (await frameCount(block)); k++) {
      await seek(block, k);
      const beyond = await block.locator(".nz-sheet").evaluate((e) => Math.max(...[...e.querySelectorAll(".nz-c, .nz-paper")].map((c) => c.getBoundingClientRect().right)) - e.getBoundingClientRect().right);
      assert.ok(beyond <= 0, `frame ${k + 1}: the spaces run ${beyond} px beyond the sheet`);
    }
    const [wide, window] = await widths(page);
    assert.ok(wide <= window, `the page is ${wide} px wide in a window of ${window} px`);
  });
});

test("at a phone's width the reading line keeps the room of its tallest reading, so the tables under it stay where they are", async () => {
  await onLesson({ width: 390, height: 844, reducedMotion: "reduce" }, async (_page, find) => {
    const block = find("normalize");
    await run(block);
    const before = await block.locator(".vt-tables").evaluate((e) => e.getBoundingClientRect().top + scrollY);
    const rows = block.locator(".vt-tables tbody tr");
    for (let k = 0; k < (await frameCount(block)); k++) {
      await seek(block, k);
      const moved = await rows.evaluateAll((all, before) => {
        const tables = all[0].closest(".vt-tables") as HTMLElement;
        const out: string[] = [];
        for (const r of all) {
          for (const type of ["pointerover", "pointermove"]) r.dispatchEvent(new PointerEvent(type, { bubbles: true, pointerType: "mouse" }));
          const by = tables.getBoundingClientRect().top + scrollY - before;
          if (Math.abs(by) > 2) out.push(`${(r as HTMLElement).innerText.split(/\s+/).slice(0, 3).join(" ")}: ${Math.round(by)} px`);
          r.dispatchEvent(new PointerEvent("pointerout", { bubbles: true, pointerType: "mouse" }));
        }
        return out;
      }, before);
      assert.deepEqual(moved, [], `frame ${k + 1}, ${await rows.count()} rows`);
    }
  });
});

test("a query found in several places has a mark for each: its row lights them all, and a place in the text lights and reads itself", async () => {
  await onLesson(STILL, async (page, find) => {
    const block = find("normalize");
    await boxes(block).nth(0).fill("Aden, aden, ADEN");
    await boxes(block).nth(1).fill("aden");
    await boxes(block).nth(2).fill("turbo:normalize:case-fold");
    await run(block);
    const lit = (): Promise<number[]> => block.locator(".nz-band.nz-hit").evaluateAll((all) => all.flatMap((e, i) => (e.classList.contains("lit") ? [i] : [])));
    // The text as sent again, with the three places mapped back.
    assert.equal(await block.locator(".nz-band.nz-hit").count(), 3);
    await block.locator("ul.nz-queries > li.nz-q").first().hover();
    assert.deepEqual(await lit(), [0, 1, 2]);
    assert.equal(await line(block), '"aden" is bytes 0 to 4 of the last view and maps back to bytes 0 to 4 of the text you sent, and in 2 more places.');
    await page.mouse.move(1, 1);
    for (const [k, bytes] of [[0, "0 to 4"], [1, "6 to 10"], [2, "12 to 16"]] as [number, string][]) {
      const at = (await block.locator(".nz-band.nz-hit").nth(k).boundingBox())!;
      await page.mouse.move(at.x + at.width / 2, at.y + at.height / 2);
      assert.equal(await line(block), `"aden" is bytes ${bytes} of the last view and maps back to bytes ${bytes} of the text you sent, place ${k + 1} of 3.`);
      assert.deepEqual(await lit(), [k]);
      assert.equal(await block.locator("ul.nz-queries > li.nz-q.lit").count(), 1, "its query is lit too");
    }
  });
});

test("a long text scrolls in its own sheet, and what the keys or a row of a table reach is brought into sight there", async () => {
  await onLesson(STILL, async (page, find) => {
    const block = find("normalize");
    const words = Array.from({ length: 180 }, (_, i) => `Suez${i}`).join(" ");
    await boxes(block).nth(0).fill(`${words} Bombay`);
    await boxes(block).nth(1).fill("suez0\nbombay");
    await boxes(block).nth(2).fill("turbo:normalize:case-fold");
    await run(block);
    const sheet = block.locator("section.nz-sheet");
    const [high, room] = await sheet.evaluate((e) => [e.scrollHeight, e.clientHeight]);
    assert.ok(room <= 600 && high > room + 100, `${high} px of text in a sheet of ${room} px`);
    /** Whether the last query's mark is inside the part of the sheet that is seen. */
    const seen = (): Promise<boolean> =>
      sheet.evaluate((e) => {
        const [mark, box] = [e.querySelector('.nz-band[data-m="q1"]')!.getBoundingClientRect(), e.getBoundingClientRect()];
        return mark.top >= box.top && mark.bottom <= box.bottom;
      });
    assert.equal(await seen(), false, "Bombay is the last word");
    await sheet.focus();
    const page0 = await page.evaluate(() => scrollY);
    await page.keyboard.press("End");
    assert.equal(await seen(), true, "End goes to it");
    assert.equal(await page.evaluate(() => scrollY), page0, "the sheet scrolls, not the page");
    await page.keyboard.press("Home");
    assert.equal(await seen(), false, "Home goes back");
    await page.keyboard.press("Escape");
    await block.locator('div.turbo-scroll[aria-label="The queries, one per row"] tbody tr').nth(1).hover();
    assert.equal(await seen(), true, "its row in the table");
  });
});

test("the text that is sent is the text in the box, with the spaces at the ends of its lines and its blank lines, and so is the command's", async () => {
  await onLesson(STILL, async (page, find) => {
    const block = find("normalize");
    const typed = "\u00a0Suez \n\n  \nLondres\u00a0";
    await boxes(block).nth(0).fill(typed);
    const sent = calls(page, METHOD);
    await run(block);
    assert.equal(fromBinary(AnalyzePipelineRequestSchema, message(sent.bodies[0], true)).text, typed);
    const command = await shownCommand(block);
    assert.ok(command.includes("--text '\u00a0Suez \\u{A}\\u{A}  ' --text 'Londres\u00a0' "), command);
  });
});
