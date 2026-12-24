// How the picture of the lesson "Document structure" behaves, in a real
// browser against the runner's own server (its block needs no model): the
// story frame by frame, the page turned by the slider and by a drag, and
// a card read under the pointer, by the keys, by a finger and from the
// table. What the block sends and what its table says is held in
// learn-structure.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator, Page } from "playwright";
import { boxes, clockButton, counter, frameCount, litRows, narration, narrations, oneTableStop, pictureLeft, press, run, scrolled, seek, tabOrder, ticked, walkTable, widths, type Opened } from "./lesson-page.js";
import { card, cards, front, LESSON, off, onLesson, read, reading, SHIRTS, turner, underHeadings, WAY, type Blocks } from "./structure-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
const lesson = (o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> => onLesson(BASE, o, body);

const IDLE = "Point at a card to see what it is part of.";
/** What the line under the picture says of the two shirts. */
const OF_SHIRTS = "section Around the World in Eighty Days \u203a section The luggage \u203a list \u203a list item Mr. Fogg's carpet bag \u203a list \u203a list item \u203a paragraph two shirts: bytes 550 to 560.";

const scroller = (block: Locator): Locator => block.locator(".pl-scroll");
const rowsOf = (block: Locator): Locator => block.locator(".pl-rows tbody tr");

/** Where each level is drawn: how far its cards have moved from the page. */
const shifts = (block: Locator): Promise<string[]> => block.locator(".pl-level").evaluateAll((all) => all.map((g) => g.getAttribute("transform") ?? ""));

test("the story takes the blocks off the page a level at a time, and ends with everything the two shirts are part of", async () => {
  await lesson(DESK, async (_page, { blocks }) => {
    await run(blocks);
    assert.equal(await counter(blocks).textContent(), "Frame 9 of 9", "reduced motion opens on the last frame");
    assert.equal(await clockButton(blocks, "play").isVisible(), false);
    assert.deepEqual(await narrations(blocks), [
      "The page is a text of 24 lines and 645 bytes. So far that is all a program knows about it.",
      "The heading Around the World in Eighty Days opens a section: the heading and everything under it. Here that is the whole page.",
      "Inside it are 2 sections, 1 heading and 1 paragraph.",
      "Inside those are 2 headings, 1 list and 1 table.",
      "Inside those are 1 list item and 9 table rows.",
      "Inside those are 1 paragraph, 1 list and 27 table cells. The list is part of the item Mr. Fogg's carpet bag.",
      "Inside those are 4 list items.",
      "Inside those are 4 paragraphs.",
      "two shirts is part of Mr. Fogg's carpet bag, The luggage and Around the World in Eighty Days.",
    ]);
    for (let f = 0; f < 9; f++) {
      await seek(blocks, f);
      const levels = Math.min(f, 7);
      assert.equal(await front(blocks), f === 0, `frame ${f + 1} shows the page ${f === 0 ? "from the front" : "turned"}`);
      assert.deepEqual(await off(blocks), Array.from({ length: levels }, (_, i) => i + 1), `the levels that have come off in frame ${f + 1}`);
      // A level that has come off stands in front of the one before it, and the others lie on the last of them.
      assert.equal(new Set(await shifts(blocks)).size, levels + 1, `the levels are in ${levels + 1} places in frame ${f + 1}`);
      assert.deepEqual(await cards(blocks), f === 8 ? WAY : [], `the cards that are lit in frame ${f + 1}`);
    }
    LESSON.says("At the end of the picture, these seven cards have a thick outline.");
    assert.equal(WAY.length, 7);
    assert.deepEqual(await cards(blocks, "top"), [SHIRTS]);
    // The headings and the item that the last sentence names stay as they are.
    assert.deepEqual(await Promise.all([1, 43, 46, SHIRTS].map(async (i) => ((await card(blocks, i).textContent()) ?? "").trim())), ["# Around the World in Eighty Days", "## The luggage", "Mr. Fogg's carpet bag", "two shirts"]);
    assert.deepEqual(await cards(blocks, "name"), [1, 43, 46, SHIRTS]);
  });
});

test("the story plays by itself, and Pause, Step, Back and the scrubber move it a frame at a time", async () => {
  await lesson({ width: 1280, height: 1000, reducedMotion: "no-preference" }, async (page, { blocks }) => {
    await run(blocks);
    assert.equal(await frameCount(blocks), 9);
    const play = clockButton(blocks, "play");
    assert.equal(await play.textContent(), "Pause");
    if ((await counter(blocks).textContent()) === "Frame 1 of 9") await ticked(blocks, "Frame 1 of 9", 20_000);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    // The move into a frame ends with all of its levels off the page.
    const settled = async (n: number): Promise<void> => {
      for (let i = 0; i < 80 && (await off(blocks)).length !== n; i++) await page.waitForTimeout(50);
      assert.equal((await off(blocks)).length, n);
    };
    const at = Number(/^Frame (\d+) of 9$/.exec((await counter(blocks).textContent()) ?? "")?.[1]);
    await settled(at - 1);
    await clockButton(blocks, "step").click();
    assert.equal(await counter(blocks).textContent(), `Frame ${at + 1} of 9`);
    await settled(at);
    for (let i = 0; i < at; i++) await clockButton(blocks, "back").click();
    assert.equal(await counter(blocks).textContent(), "Frame 1 of 9");
    await settled(0);
    for (let i = 0; i < 60 && !(await front(blocks)); i++) await page.waitForTimeout(50);
    assert.equal(await front(blocks), true, "the page is seen from the front again");
    await seek(blocks, 8);
    assert.equal(await clockButton(blocks, "step").isDisabled(), true);
  });
});

test("nothing under the picture moves from one frame to the next, and the cards stay inside it", async () => {
  for (const [name, o] of [["desktop", DESK], ["phone", { width: 390, height: 844, reducedMotion: "reduce" }]] as [string, Opened][]) {
    await lesson(o, async (_page, { blocks }) => {
      await run(blocks);
      const seen = new Set<string>();
      for (let f = 0; f < 9; f++) {
        await seek(blocks, f);
        const stage = blocks.locator(".pl-stage");
        seen.add(
          await stage.evaluate((s) => {
            const top = s.getBoundingClientRect().top;
            return [".pl-view", ".pl-under", ".turbo-clock", ".vt-reads-box"].map((c) => Math.round((s.querySelector(c)?.getBoundingClientRect().top ?? 0) - top)).join(" ") + ` ${Math.round(s.getBoundingClientRect().height)}`;
          }),
        );
        const out = await blocks.locator(".pl-view").evaluate((v) => {
          const box = v.getBoundingClientRect();
          return [...v.querySelectorAll(".pl-card, .pl-sheet, text")].filter((c) => {
            const r = c.getBoundingClientRect();
            return r.left < box.left - 0.5 || r.right > box.right + 0.5 || r.top < box.top - 0.5 || r.bottom > box.bottom + 0.5;
          }).length;
        });
        assert.equal(out, 0, `${name}: cards or words that leave the picture in frame ${f + 1}`);
      }
      assert.equal(seen.size, 1, `${name}: ${[...seen].join(" | ")}`);
    });
  }
});

test("a card reads what it is part of, in the picture, by the keys and from the table", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    await run(blocks);
    await page.mouse.move(1, 1);
    assert.equal(await read(blocks), IDLE);
    await card(blocks, SHIRTS).hover();
    assert.equal(await read(blocks), OF_SHIRTS);
    assert.deepEqual([await cards(blocks), await cards(blocks, "top"), await litRows(rowsOf(blocks))], [WAY, [SHIRTS], [SHIRTS]]);
    // A cell of the table is its words alone, and the row it is in is there as the page has it.
    await card(blocks, 33).hover();
    assert.equal(await read(blocks), "section Around the World in Eighty Days \u203a section The route \u203a table \u203a table row | Yokohama | San Francisco | 22 | \u203a table cell 22: bytes 418 to 420.");
    assert.deepEqual(await cards(blocks, "top"), [33]);
    await page.mouse.move(1, 1);
    assert.deepEqual([await read(blocks), await cards(blocks), await litRows(rowsOf(blocks))], [IDLE, WAY, []], "with nothing pointed at, the last frame has its own cards lit");

    // The table: the same card is lit and the same line read, under the pointer and by the keys.
    const row = rowsOf(blocks).nth(SHIRTS);
    await row.scrollIntoViewIfNeeded();
    await row.hover();
    assert.equal(await read(blocks), OF_SHIRTS);
    assert.deepEqual(await cards(blocks), WAY);
    await page.mouse.move(1, 1);
    await oneTableStop(page, scroller(blocks), "blocks");
    await walkTable(page, scroller(blocks), rowsOf(blocks), reading(blocks), "blocks");
    const { least, over } = await underHeadings(page, scroller(blocks), 14);
    assert.ok(least >= 0 && over < 0, `a row walked to is ${least} px under the headings, which begin ${over} px under the top of their box`);
    await pictureLeft(page, blocks.locator(".pl-view"), scroller(blocks), rowsOf(blocks), reading(blocks), "blocks");
  });
});

test("the keys walk the cards: Left and Right in the order of the text, Up to the block around one, Down into it", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    await run(blocks);
    await page.mouse.move(1, 1);
    const view = blocks.locator(".pl-view");
    /** What a screen reader hears after a key: every live text of the block that has words. */
    const heard = (): Promise<string[]> => blocks.locator('[aria-live="polite"]').evaluateAll((all) => all.map((e) => e.textContent ?? "").filter(Boolean));
    await view.focus();
    // The walk starts from the card that is lit, and a screen reader hears each one it comes to.
    for (const [key, at] of [["ArrowRight", 50], ["ArrowLeft", 49], ["ArrowLeft", 48], ["ArrowUp", 47], ["ArrowUp", 45], ["ArrowDown", 46], ["Home", 0], ["ArrowUp", 0], ["End", 55], ["ArrowRight", 55]] as [string, number][]) {
      await page.keyboard.press(key);
      assert.deepEqual(await cards(blocks, "top"), [at], `${key} goes to block ${at}`);
      assert.deepEqual(await litRows(rowsOf(blocks)), [at], `${key} lights row ${at + 1} of the table`);
      assert.deepEqual(await heard(), [await read(blocks)], `${key} is heard once, as it is read`);
    }
    // With Alt, Ctrl or the Windows key a key is the browser's own.
    for (const key of ["Control+Home", "Alt+ArrowLeft", "Meta+ArrowUp"]) {
      await page.keyboard.press(key);
      assert.deepEqual(await cards(blocks, "top"), [55], key);
    }
    await page.keyboard.press("Escape");
    assert.deepEqual([await read(blocks), await cards(blocks)], [IDLE, WAY]);
    // A click leaves the keys where it was: they go on from that card.
    await card(blocks, 33).click();
    await page.mouse.move(1, 1);
    await page.keyboard.press("ArrowUp");
    assert.deepEqual(await cards(blocks, "top"), [30], "the row that has the cell");
    await page.keyboard.press("Escape");

    // In a frame before the last, the keys go only to the blocks that have come off.
    await seek(blocks, 2);
    await view.focus();
    const seen: number[] = [];
    for (const key of ["Home", ...Array<string>(6).fill("ArrowRight")]) {
      await page.keyboard.press(key);
      seen.push((await cards(blocks, "top"))[0]);
    }
    assert.deepEqual(seen, [0, 1, 2, 3, 42, 42, 42], "the whole page, its heading, its paragraph and its two sections");
    // While the mouse reads a row of the table whose card is still on the page, the keys go on from the block around it that has come off.
    await rowsOf(blocks).nth(SHIRTS).scrollIntoViewIfNeeded();
    await rowsOf(blocks).nth(SHIRTS).hover();
    assert.equal(await read(blocks), OF_SHIRTS);
    await view.evaluate((v) => (v as SVGElement).focus({ preventScroll: true }));
    await page.keyboard.press("ArrowLeft");
    assert.deepEqual(await cards(blocks, "top"), [3], "from the second section to the first");
    await page.mouse.move(1, 1);
    // Leaving the picture lets go of the card.
    await page.keyboard.press("Tab");
    assert.deepEqual([await read(blocks), await cards(blocks)], [IDLE, []]);
    assert.deepEqual((await tabOrder(page, blocks.locator(".pl-stage"))).slice(0, 3), ["svg The page and its blocks. The arrow keys walk them: Up goes to the block around the current one, Down into it.", "input range", "button Back"]);
  });
});

test("a card that is still on the page is not pointed at: the block around it that has come off is", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    await run(blocks);
    const box = await blocks.locator(".pl-view").boundingBox();
    if (!box) throw new Error("the picture has no box");
    // On the page from the front, in the first frame nothing has come off but the page itself can be read.
    for (const [frame, want] of [[0, 0], [1, 0], [2, 42], [3, 44], [4, 45], [5, 47], [6, 48], [7, 49]]) {
      await seek(blocks, frame);
      const at = await card(blocks, SHIRTS).locator("text").boundingBox();
      if (!at) throw new Error("the card has no words");
      await page.mouse.move(at.x + at.width / 2, at.y + at.height / 2);
      assert.deepEqual(await cards(blocks, "top"), [want], `frame ${frame + 1} reads block ${want}`);
      await page.mouse.move(1, 1);
    }
  });
});

test("the slider and a drag to the side turn the page, and it stays as it was turned", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    await run(blocks);
    const slider = turner(blocks);
    assert.equal(await slider.getAttribute("aria-valuetext"), "rotated by 40 degrees");
    await slider.focus();
    await page.keyboard.press("Home");
    assert.equal(await slider.getAttribute("aria-valuetext"), "seen from the front");
    assert.equal(await front(blocks), true);
    await page.keyboard.press("End");
    const most = Number(await slider.getAttribute("max"));
    assert.equal(await slider.getAttribute("aria-valuetext"), `rotated by ${most} degrees`);
    assert.equal(await front(blocks), false);

    const view = blocks.locator(".pl-view");
    await view.scrollIntoViewIfNeeded();
    const box = await view.boundingBox();
    if (!box) throw new Error("the picture has no box");
    const drag = async (by: number, ends = true): Promise<number> => {
      const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
      await page.mouse.move(x, y);
      await page.mouse.down();
      await page.mouse.move(x + by, y + 5, { steps: 6 });
      if (ends) await page.mouse.up();
      return Number(await slider.inputValue());
    };
    const half = await drag(-150);
    assert.ok(half > 0 && half < most, `150 px to the left turn it back to ${half} degrees`);
    assert.ok((await drag(60)) > half, "a drag to the right turns it further");
    const kept = Number(await slider.inputValue());
    assert.equal(await drag(3), kept, "a click that slips by 3 px turns nothing");
    // The next frames keep the turn, and the first one shows the page from the front whatever it is.
    await seek(blocks, 4);
    assert.equal(Number(await slider.inputValue()), kept);
    await seek(blocks, 0);
    assert.equal(await front(blocks), true);
    await seek(blocks, 1);
    assert.equal(Number(await slider.inputValue()), kept);
    // From far enough to the left the page is flat, and stays so.
    await drag(-600);
    assert.equal(await front(blocks), true);
    await seek(blocks, 8);
    assert.equal(await front(blocks), true);
    // A press that slips down out of the picture and is let go there does not go on when the mouse comes back.
    await drag(300);
    const now = Number(await slider.inputValue());
    const [x, y] = [box.x + box.width / 2, box.y + box.height];
    await page.mouse.move(x, y - 8);
    await page.mouse.down();
    await page.mouse.move(x + 2, y + 40, { steps: 4 });
    await page.mouse.up();
    await page.mouse.move(x - 200, y - 60, { steps: 6 });
    assert.equal(Number(await slider.inputValue()), now);
  });
});

/** The fastest the picture goes to the side while Step moves it for `ms`, in px per second of the browser's own frame time, which is what the page draws by. */
const fastest = (block: Locator, ms: number): Promise<number> =>
  block.evaluate(async (figure, long) => {
    const drawn = figure.querySelector(".pl-view > g");
    if (!drawn) throw new Error("the picture is not drawn");
    const left = (): number => Number(/translate\(([-\d.]+)/.exec(drawn.getAttribute("transform") ?? "")?.[1]);
    const seen: [t: number, left: number][] = [];
    (figure.querySelector(".turbo-step") as HTMLElement).click();
    await new Promise<void>((done) => {
      const next = (t: number): void => {
        seen.push([t, left()]);
        if (t - seen[0][0] < long) requestAnimationFrame(next);
        else done();
      };
      requestAnimationFrame(next);
    });
    return Math.max(...seen.slice(1).map(([t, x], i) => (1000 * Math.abs(x - seen[i][1])) / (t - seen[i][0])));
  }, ms);

test("a move into the next frame ends where it was going: the picture does not jump at its end", async () => {
  await lesson({ width: 1280, height: 1000, reducedMotion: "no-preference" }, async (page, { blocks }) => {
    await run(blocks);
    await clockButton(blocks, "play").click();
    await seek(blocks, 0);
    await page.waitForTimeout(100);
    for (let f = 1; f <= 7; f++) {
      // The longest way is 33 px in a move of 1.5 s, and its fastest part goes at 90 px a second. A jump of 2 px from one frame to the next is faster than that.
      const speed = await fastest(blocks, 1700);
      assert.ok(speed < 110, `into frame ${f + 1} the picture goes at up to ${speed.toFixed(0)} px a second`);
    }
  });
});

test("the slider turns the page while its cards are on their way, and they come off all the same", async () => {
  await lesson({ width: 1280, height: 1000, reducedMotion: "no-preference" }, async (page, { blocks }) => {
    await run(blocks);
    await clockButton(blocks, "play").click();
    await seek(blocks, 3);
    await page.waitForTimeout(100);
    await clockButton(blocks, "step").click();
    await page.waitForTimeout(300);
    await turner(blocks).fill("20");
    for (let i = 0; i < 60 && (await off(blocks)).length < 4; i++) await page.waitForTimeout(50);
    assert.deepEqual([await off(blocks), await turner(blocks).inputValue()], [[1, 2, 3, 4], "20"]);
  });
});

test("the picture is drawn anew for a window of another width, and a page of the reader's own keeps its place in it", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    await run(blocks);
    for (const width of [1280, 700, 390, 1000]) {
      await page.setViewportSize({ width, height: 1000 });
      await page.waitForTimeout(200);
      const out = await blocks.locator(".pl-view").evaluate((v) => {
        const [box, room] = [v.getBoundingClientRect(), (v.parentElement as HTMLElement).getBoundingClientRect()];
        const over = [...v.querySelectorAll(".pl-card")].filter((c) => c.getBoundingClientRect().right > box.right + 0.5 || c.getBoundingClientRect().left < box.left - 0.5).length;
        return [Math.abs(box.width - room.width) < 1.5, over];
      });
      assert.deepEqual(out, [true, 0], `at ${width} px`);
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
    }
    await boxes(blocks).fill("- a train\n- a boat");
    await run(blocks);
    assert.equal(await blocks.locator(".pl-block").count(), 5);
  });
});

test("on a phone a tapped card stays read when the finger lifts, and a finger that goes sideways turns the page", async () => {
  await lesson({ width: 390, height: 844, reducedMotion: "reduce", touch: true }, async (page, { blocks }) => {
    await press(blocks);
    await blocks.locator(".turbo-clock").waitFor();
    await scrolled(page);
    const shirts = card(blocks, SHIRTS);
    await shirts.scrollIntoViewIfNeeded();
    await shirts.tap();
    await page.waitForTimeout(300);
    assert.equal(await read(blocks), OF_SHIRTS);
    assert.deepEqual(await cards(blocks, "top"), [SHIRTS]);
    // The line has the room it needs: nothing under it moves when it is read.
    const high = (): Promise<number> => blocks.locator(".pl-stage").evaluate((s) => Math.round(s.getBoundingClientRect().height));
    const before = await high();
    await card(blocks, 33).tap();
    await page.waitForTimeout(300);
    assert.ok((await read(blocks)).endsWith("table cell 22: bytes 418 to 420."));
    assert.equal(await high(), before);

    const box = await blocks.locator(".pl-view").boundingBox();
    if (!box) throw new Error("the picture has no box");
    const finger = await page.context().newCDPSession(page);
    const [x, y] = [box.x + box.width * 0.7, box.y + box.height / 2];
    const was = Number(await turner(blocks).inputValue());
    await finger.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y }] });
    for (let i = 1; i <= 8; i++) await finger.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x: x - 12 * i, y }] });
    await finger.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    assert.ok(Number(await turner(blocks).inputValue()) < was, `the page was turned by ${was} degrees and is now by ${await turner(blocks).inputValue()}`);
    // Two fingers zoom the page, over the picture too, and one that goes up or down scrolls it.
    assert.equal(await blocks.locator(".pl-view").evaluate((v) => getComputedStyle(v).touchAction), "pan-y pinch-zoom");
    const [wide, inner] = await widths(page);
    assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
  });
});

test("the picture has a name for a screen reader, and says each frame as it changes", async () => {
  await lesson(DESK, async (page, { blocks }) => {
    await run(blocks);
    const view = blocks.locator(".pl-view");
    assert.deepEqual([await view.getAttribute("role"), await view.getAttribute("tabindex")], ["group", "0"]);
    assert.equal(await narration(blocks).getAttribute("role"), "status");
    // Its words are read in the line under it and in the table. In the picture they would come in the order of the cards.
    assert.equal(await blocks.locator(".pl-view > g").getAttribute("aria-hidden"), "true");
    assert.equal(await reading(blocks).getAttribute("aria-live"), "off", "what the mouse points at is not read aloud");
    await view.focus();
    await page.keyboard.press("Home");
    assert.equal(await reading(blocks).getAttribute("aria-live"), "polite", "what the keys walk to is");
    // The table is named by its caption.
    const table = blocks.locator(".pl-rows");
    assert.equal(await table.getAttribute("aria-labelledby"), await blocks.locator(".vt-caption").getAttribute("id"));
  });
});
