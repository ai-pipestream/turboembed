// How the picture of `run stems` behaves, in a real browser against the
// runner's own server (the block needs no model): the words on their way
// from the text to the cards frame by frame, the search that finds its
// card, and a word read under the pointer, by the keys and from the
// table. What the block sends and what its table says is held in
// learn-stems.test.ts, and taps in learn-taps.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator, Page } from "playwright";
import { boxes, clockButton, counter, frameCount, lineBoxes, litRows, oneTableStop, pictureLeft, run, seek, tabStops, ticked, walkTable, widths, type Opened } from "./lesson-page.js";
import { arrive, far, letters, marked, movedOut, onLesson, picture, read, reading, rowsOf, seen, setOff, tableBox, type Blocks } from "./stems-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
const lesson = (o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> => onLesson(BASE, o, body);

const IDLE = "Point at a word to see its stem and what a search for it finds.";
/** The numbers of *travel*, *traveller* and *travelled* in the lesson's first text. */
const TRAVEL = [6, 14, 17];
const word = (block: Locator, i: number): Locator => picture(block).locator(`.st-text [data-word="${i}"]`);
const card = (block: Locator, stem: string): Locator => picture(block).locator(`.st-card[data-stem="${stem}"]`);
/** The stems of the cards that are lit. */
const litCards = (block: Locator): Promise<string[]> => picture(block).locator(".st-card.lit .st-stem").allTextContents();
/** What is in the picture for the time of a move only: letters that fall, and a stem on its way to its card. */
const PASSING = ".st-falling, .st-sent";
const passing = (block: Locator): Promise<number> => picture(block).locator(PASSING).count();
/** The search as it is read in the picture: what of it can be seen. */
const searchShown = (block: Locator): Promise<string> => picture(block).locator(".st-asked").innerText();

test("the words leave the text, lose their endings and meet on the cards, and the search finds its card", async () => {
  await lesson(DESK, async (_page, { english }) => {
    await run(english);
    assert.equal(await counter(english).textContent(), "Frame 6 of 6", "reduced motion opens on the last frame");
    assert.equal(await clockButton(english, "play").isVisible(), false);
    const shown: Record<string, boolean[]> = {};
    const pale = (): Promise<boolean> => picture(english).evaluate((p) => getComputedStyle(p.querySelector(".st-text .st-stop") as Element).color !== getComputedStyle(p.querySelector(".st-text .st-w:not(.st-stop)") as Element).color);
    const struck = (): Promise<boolean> => picture(english).locator(".st-row .st-cut").first().evaluate((e) => getComputedStyle(e).textDecorationLine === "line-through");
    for (let f = 0; f < 6; f++) {
      await seek(english, f);
      for (const [name, is] of [["pale", await pale()], ["words", await seen(english, ".st-row")], ["struck", await struck()], ["cards", await seen(english, ".st-cards")], ["found", await seen(english, ".st-count-stems")]] as [string, boolean][]) (shown[name] ??= []).push(is);
      assert.deepEqual(await marked(english, "lit"), f === 5 ? TRAVEL : [], `the words lit in frame ${f + 1}`);
      assert.deepEqual(await litCards(english), f === 5 ? ["travel"] : [], `the cards lit in frame ${f + 1}`);
      assert.equal(await passing(english), 0, "nothing is on its way with reduced motion");
    }
    assert.deepEqual(shown, {
      pale: [false, true, true, true, true, true],
      words: [false, false, true, true, false, false],
      struck: [false, false, false, true, true, true],
      cards: [false, false, false, false, true, true],
      found: [false, false, false, false, false, true],
    });
    assert.deepEqual(await picture(english).locator(".st-count").allTextContents(), ["0 words found", "3 words found"]);
    // Seventeen words are pale, and the other 21 are on the 16 cards, each once.
    assert.equal(await picture(english).locator(".st-text .st-stop").count(), 17);
    assert.deepEqual([await picture(english).locator(".st-card").count(), await picture(english).locator(".st-line").count()], [16, 21]);
    assert.deepEqual(await card(english, "travel").locator(".st-line").allTextContents(), ["travel", "traveller", "travelled"]);
    assert.deepEqual(await card(english, "travel").locator(".st-cut").allTextContents(), ["ler", "led"]);
    assert.deepEqual([await card(english, "eighti").locator(".st-cut").textContent(), await picture(english).locator('.st-row [data-word="11"] .st-add').textContent()], ["y", "i"]);
  });
});

test("the words in the row are in lower case, and no letter comes in before the cut", async () => {
  await lesson(DESK, async (_page, { english }) => {
    await run(english);
    const row = async (): Promise<string[]> => (await picture(english).locator(".st-row .st-chip").allInnerTexts()).map((t) => t.trim());
    await seek(english, 2);
    assert.deepEqual((await row()).slice(0, 8), ["phileas", "fogg", "bet", "travel", "around", "world", "eighty", "days"]);
    assert.equal(await seen(english, ".st-row .st-add"), false);
    await seek(english, 3);
    assert.deepEqual((await row())[6], "eightyi");
    assert.equal(await seen(english, ".st-row .st-add"), true);
  });
});

test("the search stays as it was typed until the last frame, and its stopwords are not cut", async () => {
  await lesson(DESK, async (_page, { english }) => {
    await lineBoxes(english).fill("Once every Eighty days");
    await run(english);
    for (const f of [0, 2, 4]) {
      await seek(english, f);
      assert.equal((await searchShown(english)).replace(/\s+/g, " "), "Once every Eighty days", `frame ${f + 1}`);
    }
    await seek(english, 5);
    assert.equal((await searchShown(english)).replace(/\s+/g, " "), "Once everyi eightyi days");
    assert.deepEqual(await picture(english).locator(".st-search .st-cut").allTextContents(), ["y", "y", "s"], "once keeps its e");
    const place = (line: string): Promise<number[]> => picture(english).locator(line).evaluate((e) => [(e as HTMLElement).offsetLeft, (e as HTMLElement).offsetTop]);
    assert.deepEqual(await place(".st-taken"), await place(".st-typed"), "both lines have one place in the box");
  });
});

test("a mouse that rests on the new table after Run points at nothing until it moves", async () => {
  await lesson(DESK, async (page, { english }) => {
    await run(english);
    const row = rowsOf(english).nth(1);
    await row.scrollIntoViewIfNeeded();
    const at = await row.boundingBox();
    if (!at) throw new Error("the row has no box");
    const [x, y] = [at.x + 60, at.y + at.height / 2];
    await page.mouse.move(x, y);
    assert.deepEqual(await litRows(rowsOf(english)), [1]);
    // The same answer again, drawn under the mouse with the Enter key in the search box.
    await lineBoxes(english).focus();
    const before = await picture(english).elementHandle();
    await page.keyboard.press("Enter");
    await page.waitForFunction((p) => !(p as Element).isConnected, before);
    await picture(english).waitFor();
    // Wherever the page stands now, the mouse comes to rest on a row.
    await rowsOf(english).nth(1).evaluate((r, y) => scrollBy({ top: r.getBoundingClientRect().top + 8 - y, behavior: "instant" }), y);
    await page.waitForTimeout(400);
    assert.equal(await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.closest(".st-table tbody tr") !== null, [x, y]), true, "the mouse is on a row");
    assert.deepEqual([await read(english), await marked(english, "lit")], [IDLE, TRAVEL]);
    await page.mouse.move(x + 2, y);
    assert.equal((await litRows(rowsOf(english))).length, 1);
    assert.notEqual(await read(english), IDLE);
  });
});

test("a plain search that finds something marks it from the first frame on", async () => {
  await lesson(DESK, async (_page, { english, hamlet }) => {
    await lineBoxes(english).fill("Days");
    await run(english);
    await seek(english, 0);
    assert.deepEqual(await marked(english, "lit"), [12, 34], "the two days of the text, whatever the capitals");
    await seek(english, 5);
    assert.deepEqual(await marked(english, "lit"), [12, 29, 34], "and with them the day");
    await run(hamlet);
    await seek(hamlet, 0);
    assert.deepEqual(await marked(hamlet, "lit"), [0, 1, 2, 3, 4, 5]);
    await seek(hamlet, 5);
    assert.deepEqual([await marked(hamlet, "lit"), await litCards(hamlet)], [[], []]);
  });
});

test("the story plays by itself, Pause, Step, Back and the scrubber move it a frame at a time, and a move leaves nothing behind", async () => {
  await lesson({ width: 1280, height: 1000, reducedMotion: "no-preference" }, async (page, { english }) => {
    await run(english);
    assert.equal(await frameCount(english), 6);
    const play = clockButton(english, "play");
    assert.equal(await play.textContent(), "Pause");
    if ((await counter(english).textContent()) === "Frame 1 of 6") await ticked(english, "Frame 1 of 6", 20_000);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    const at = Number(/^Frame (\d+) of 6$/.exec((await counter(english).textContent()) ?? "")?.[1]);
    for (let i = 1; i < at; i++) await clockButton(english, "back").click();
    assert.equal(await counter(english).textContent(), "Frame 1 of 6");
    assert.equal(await passing(english), 0, "going back does not play a move");
    // Into the frame with the cuts letters fall; into the last one the stem of the search goes to its card.
    for (const [frame, what] of [[4, ".st-falling"], [6, ".st-sent"]] as [number, string][]) {
      while (Number(/^Frame (\d+)/.exec((await counter(english).textContent()) ?? "")?.[1]) < frame) await clockButton(english, "step").click();
      assert.ok((await picture(english).locator(what).count()) > 0, `${what} in the move into frame ${frame}`);
    }
    assert.equal(await clockButton(english, "step").isDisabled(), true);
    // The card lights when the search gets there, and a move that is over leaves nothing behind.
    await page.waitForFunction((c) => getComputedStyle(c as Element).transform !== "none", await card(english, "travel").elementHandle(), { timeout: 10_000 });
    await movedOut(english, PASSING);
    assert.equal(await counter(english).textContent(), "Frame 6 of 6");
    // Neither does one that is cut short.
    await seek(english, 2);
    await clockButton(english, "step").click();
    assert.ok((await passing(english)) > 0);
    await seek(english, 2);
    assert.equal(await passing(english), 0);
  });
});

test("a word printed smaller in the text leaves it without a jump", async () => {
  await lesson({ width: 390, height: 844, reducedMotion: "no-preference" }, async (page, { english }) => {
    // Give the text and the padded chips different type sizes, whatever the browser font.
    await page.addStyleTag({ content: ".st-picture .st-text { font-size: 0.7rem }" });
    await lineBoxes(english).fill("travels every day");
    await run(english);
    if ((await clockButton(english, "play").textContent()) === "Pause") await clockButton(english, "play").click();
    await seek(english, 1);
    const text = await letters(english, ".st-text .st-w:not(.st-stop)");
    await setOff(english);
    const leaving = await letters(english, ".st-row .st-chip");
    assert.ok(far(leaving, text) < 1.5, `out of the smaller text: ${far(leaving, text)} px`);
    await arrive(english);
    const chips = await letters(english, ".st-row .st-chip");
    assert.ok(chips.every((chip, i) => chip.high > text[i].high * 1.2), "the words grow on the way to their chips");
  });
});

test("each word comes from where it was, its letters fall from where they stood, and the search lands on its cards", async () => {
  await lesson({ width: 1280, height: 1000, reducedMotion: "no-preference" }, async (_page, { english }) => {
    await lineBoxes(english).fill("travels every day");
    await run(english);
    if ((await clockButton(english, "play").textContent()) === "Pause") await clockButton(english, "play").click();
    await seek(english, 1);
    const high = (all: readonly { high: number }[]): number[] => all.map((l) => Math.round(l.high));
    // Out of the text, as big as they are there.
    const text = await letters(english, ".st-text .st-w:not(.st-stop)");
    await setOff(english);
    const leaving = await letters(english, ".st-row .st-chip");
    assert.ok(far(leaving, text) < 1.5, `out of the text: ${far(leaving, text)} px`);
    assert.deepEqual(high(leaving), high(text));
    // The letters fall from the end of their own word.
    await setOff(english);
    assert.equal(await picture(english).locator(".st-row .st-falling").count(), 11);
    assert.ok(far(await letters(english, ".st-row .st-falling"), await letters(english, ".st-row .st-cut")) < 1.5);
    // From the row onto the cards.
    const order = (all: Awaited<ReturnType<typeof letters>>): typeof all => [...all].sort((a, b) => Number(a.of) - Number(b.of));
    const row = await letters(english, ".st-row .st-chip");
    await setOff(english);
    const lines = order(await letters(english, ".st-line"));
    assert.ok(far(lines, row) < 1.5, `out of the row: ${far(lines, row)} px`);
    assert.deepEqual(high(lines), high(row));
    // The three stems of the search, each to the card that has it.
    await setOff(english);
    const stems = await picture(english).locator(".st-sent").allTextContents();
    assert.deepEqual(stems, ["travel", "everi", "day"]);
    const sent = await letters(english, ".st-sent");
    assert.ok(far(sent, await letters(english, ".st-search .st-chip")) < 1.5);
    await arrive(english);
    const landed = await letters(english, ".st-sent");
    for (const [k, stem] of stems.entries()) {
      const [name] = await letters(english, `.st-card[data-stem="${stem}"] .st-stem`);
      assert.ok(Math.hypot(landed[k].left - name.left, landed[k].top - name.top) < 6, `${stem} lands on its card`);
    }
  });
});

test("nothing moves from one frame to the next but the words that fly, nor when a word is read, and nothing leaves the picture", async () => {
  const LONG = "Der Donaudampfschifffahrtsgesellschaftskapitän fuhr mit dem Rindfleischetikettierungsüberwachungsaufgabengesetz.";
  for (const [name, o] of [["desktop", DESK], ["phone", { width: 390, height: 844, reducedMotion: "reduce" }]] as [string, Opened][]) {
    await lesson(o, async (page, blocks) => {
      const all: [string, Locator][] = [["English", blocks.english], ["French", blocks.french], ["Finnish", blocks.finnish], ["Hamlet", blocks.hamlet], ["long words", blocks.english]];
      for (const [text, block] of all) {
        if (text === "long words") {
          await boxes(block).fill(LONG);
          await block.locator("label.turbo-pick", { hasText: "Language" }).locator("select").selectOption("de");
        }
        await run(block);
        const seenAt = new Set<string>();
        /** Where the parts `what` have their place, and how wide they are. */
        const laid = (what: string): Promise<string[]> => picture(block).locator(what).evaluateAll((all) => all.map((e) => [e.textContent, (e as HTMLElement).offsetLeft, (e as HTMLElement).offsetTop, (e as HTMLElement).offsetWidth].join(" ")));
        const row: string[][] = [];
        for (let f = 0; f < (await frameCount(block)); f++) {
          await seek(block, f);
          if (f === 2 || f === 3) row.push(await laid(".st-row .st-chip"));
          seenAt.add(
            await block.locator(".st-stage").evaluate((s) => {
              const top = s.getBoundingClientRect().top;
              return [".st-search", ".st-text", ".st-bench", ".turbo-clock", ".vt-reads"].map((c) => Math.round((s.querySelector(c)?.getBoundingClientRect().top ?? 0) - top)).join(" ") + ` ${Math.round(s.getBoundingClientRect().height)}`;
            }),
          );
        }
        assert.equal(seenAt.size, 1, `${name}, ${text}: ${[...seenAt].join(" | ")}`);
        assert.deepEqual(row[1], row[0], `${name}, ${text}: the words stay where they are when they lose their endings`);
        // The keys walk every word of the text, and no card makes room for the one that is read.
        const cards = await laid(".st-card, .st-line");
        await picture(block).focus();
        for (let w = 0; w < (await picture(block).locator(".st-text .st-w").count()); w++) {
          await page.keyboard.press("ArrowRight");
          assert.deepEqual(await marked(block, "main"), [w]);
          assert.deepEqual(await laid(".st-card, .st-line"), cards, `${name}, ${text}: the cards while word ${w + 1} is read`);
        }
        await page.keyboard.press("Escape");
        const out = await picture(block).evaluate((p) => {
          const box = p.getBoundingClientRect();
          return [...p.querySelectorAll(".st-search, .st-w, .st-chip, .st-card, .st-line, .st-count")].flatMap((c) => {
            const r = c.getBoundingClientRect();
            return r.width && (r.left < box.left - 4 || r.right > box.right + 4) ? [`${c.className} ${c.textContent}`] : [];
          });
        });
        assert.deepEqual(out, [], `${name}, ${text}: what leaves the picture`);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `${name}, ${text}: the page is ${wide} px wide in a window of ${inner} px`);
      }
    });
  }
});

test("a word reads its stem and what a search for it finds, in the text, on a card, by the keys and from the table", async () => {
  const OF_TRAVELLER = "“traveller” has the stem “travel”. 3 words of the text have it: travel, traveller and travelled. A search for the word before stemming finds 1.";
  await lesson(DESK, async (page, { english }) => {
    await run(english);
    await page.mouse.move(1, 1);
    assert.equal(await read(english), IDLE);
    await word(english, 14).hover();
    assert.equal(await read(english), OF_TRAVELLER);
    assert.deepEqual([await marked(english, "lit"), await marked(english, "main"), await litCards(english), await litRows(rowsOf(english))], [TRAVEL, [14], ["travel"], [0]]);
    // The same word on its card, then the card's stem.
    await card(english, "travel").locator('[data-word="14"]').hover();
    assert.equal(await read(english), OF_TRAVELLER);
    await card(english, "day").locator(".st-stem").hover();
    assert.equal(await read(english), "The stem “day”. 3 words of the text have it: days (2 times) and day.");
    assert.deepEqual([await marked(english, "lit"), await marked(english, "main"), await litCards(english), await litRows(rowsOf(english))], [[12, 29, 34], [], ["day"], [1]]);
    // A stopword lights the places it is at, and no card.
    await word(english, 8).hover();
    assert.equal(await read(english), "“the” is on the list of English stopwords. The text has it 3 times.");
    assert.deepEqual([(await marked(english, "lit")).length, await litCards(english), await litRows(rowsOf(english))], [3, [], []]);
    await page.mouse.move(1, 1);
    assert.deepEqual([await read(english), await marked(english, "lit"), await litCards(english)], [IDLE, TRAVEL, ["travel"]], "with nothing pointed at, the last frame has its own words lit");

    // The keys: one Tab stop, Right and Left walk the words, and a walk goes on from a clicked word.
    assert.equal(await tabStops(picture(english)), 1);
    await picture(english).focus();
    const pressed = async (key: string): Promise<number[]> => (await page.keyboard.press(key), marked(english, "main"));
    assert.deepEqual([await pressed("ArrowRight"), await pressed("ArrowRight"), await pressed("ArrowLeft"), await pressed("ArrowLeft"), await pressed("End"), await pressed("ArrowRight"), await pressed("Home")], [[0], [1], [0], [0], [37], [37], [0]]);
    assert.equal(await read(english), "“Phileas” has the stem “philea”. 1 word of the text has it: Phileas.");
    assert.deepEqual([await pressed("Escape"), await read(english)], [[], IDLE]);
    await word(english, 14).click();
    assert.deepEqual(await pressed("ArrowRight"), [15]);
    await page.mouse.move(1, 1);
    await page.keyboard.press("Tab");
    assert.equal(await read(english), IDLE, "leaving the picture ends the walk");

    // The table walks its rows, and is one Tab stop too.
    const rows = rowsOf(english);
    await walkTable(page, tableBox(english), rows, reading(english), "stems");
    await oneTableStop(page, tableBox(english), "stems");
    await pictureLeft(page, picture(english), tableBox(english), rows, reading(english), "stems");
  });
});
