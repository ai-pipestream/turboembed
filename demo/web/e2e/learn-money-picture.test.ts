// The picture of the lesson "The currency behind a dollar sign" in a real
// browser: how the names are counted, how the letters and the flaps get
// to the amounts and what an undecided one gets instead, what a reader
// can point at, tap and walk with the keys, and that it keeps its size
// and stays inside its frame. A move is taken by hand, so that no test
// depends on how fast the machine is. What the page says is in
// learn-money.test.ts, and money-page.ts has what both share. A tap is
// held in learn-taps.test.ts too, as in every lesson.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator } from "playwright";
import { byHand, clockButton, frameCount, litRows, narration, oneTableStop, pictureLeft, run, seek, tabStops, walkTable } from "./lesson-page.js";
import { amountMark, boardRow, coin, coins, DESK, lit, nameMark, onLesson, paused, PHONE, picture, read, reading, rowsOf, runWith, shown, tableBox, type Blocks } from "./money-page.js";

const IDLE = "Point at an amount, a name or a coin to see what the server says of it.";
const MOVING = { ...DESK, reducedMotion: "no-preference" } as const;
const NONE = { amounts: [], names: [], rows: [], coins: [] };
const upTo = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

/** Runs a block whose moves are on and goes to frame `f`, counted from 0. What comes back takes the step into the next one by hand. */
async function before(block: Locator, f: number): Promise<(ms: number) => Promise<void>> {
  await run(block);
  await paused(block);
  await seek(block, f);
  return byHand(block);
}

/** What `what` gives every 40 ms of a move, each value once. */
async function during<T>(to: (ms: number) => Promise<void>, what: () => Promise<T>): Promise<T[]> {
  const seen: T[] = [];
  for (let ms = 0; ms <= 3600; ms += 40) {
    await to(ms);
    const now = await what();
    if (JSON.stringify(now) !== JSON.stringify(seen.at(-1))) seen.push(now);
  }
  return seen;
}

/** The letters before each amount that can be seen now: the old ones lie over the new ones until these are there. */
const letters = (block: Locator): Promise<string[]> =>
  picture(block).locator(".mo-slot").evaluateAll((all) => all.map((slot) => {
    const old = slot.querySelector(".mo-was");
    return old && getComputedStyle(old).opacity === "1" ? (old.textContent ?? "") : (slot.firstChild?.textContent ?? "");
  }));
/** The rows of the board with a flap that is still to turn, or turns. */
const turning = (block: Locator): Promise<number[]> =>
  picture(block).locator(".mo-row[data-amount]").evaluateAll((all) => all.flatMap((row, i) => ([...row.querySelectorAll(".fl-half")].some((h) => getComputedStyle(h).opacity !== "0") ? [i] : [])));
/** What a move puts into the picture only for its time. */
const passing = (block: Locator): Locator => picture(block).locator(".mo-sent, .mo-was, .mo-step, .mo-glint, .fl-half");

test("the names go to the coin of their country one after another, and it counts them", async () => {
  await onLesson(MOVING, async (_page, { evidence }) => {
    const to = await before(evidence, 0);
    const count = (): Promise<string> => coin(evidence, "Australia").locator(".mo-count").evaluateAll((all) => all.filter((c) => Number(getComputedStyle(c).opacity) > 0.5).map((c) => c.textContent).join());
    assert.deepEqual(await during(to, count), ["", "1", "2", "3", "4", "5", "6"]);
    assert.equal(await picture(evidence).locator(".mo-named").count(), 6);
  });
});

test("the letter of the decided currency reaches the amounts one after another, and the board turns with them", async () => {
  await onLesson(MOVING, async (_page, { evidence }) => {
    const to = await before(evidence, 2);
    const rows: number[][] = [];
    const seen = await during(to, async () => {
      const now = await turning(evidence);
      if (JSON.stringify(now) !== JSON.stringify(rows.at(-1))) rows.push(now);
      return letters(evidence);
    });
    assert.deepEqual(seen, upTo(9).map((n) => upTo(9).map((i) => (i <= n ? "A" : "US"))), "each is US until its A is there");
    assert.deepEqual(rows, upTo(9).map((n) => upTo(8).map((i) => i + 1).slice(n)), "the rows come to rest in the order of the text, and the first one never turns");
    assert.deepEqual(await shown(evidence), upTo(9).map((i) => ["A", "AUD", i ? "DOCUMENT" : "WRITTEN", "known"]));
  });
});

test("an amount that stays undecided gets question marks, and no letter flies to it", async () => {
  await onLesson(MOVING, async (_page, { cafe, two }) => {
    for (const [block, f, first] of [[cafe, 1, ["US"]], [two, 2, ["C", "US"]]] as [Locator, number, string[]][]) {
      const to = await before(block, f);
      assert.equal(await narration(block).textContent().then((s) => s?.includes(" stays undecided")), true);
      assert.deepEqual(await during(to, () => letters(block)), [first, first.map((l) => (l === "US" ? "?" : l))]);
      assert.equal(await picture(block).locator(".mo-letter").count(), 0);
      assert.deepEqual([(await shown(block)).at(-1), await turning(block)], [["?", "???", "UNDECIDED", "open"], []]);
    }
  });
});

test("what keeps an amount undecided is marked when the currencies are decided, and not before", async () => {
  await onLesson(DESK, async (_page, { cafe, two, agency }) => {
    /** The countries whose coin is marked so, and the look of the agency's name in the text. */
    const against = async (block: Locator): Promise<string[]> => (await coins(block)).filter((c) => c.endsWith(" open")).concat(await picture(block).locator('.mo-agency[data-tone="open"]').allTextContents());
    for (const [block, from, marked] of [[cafe, 2, []], [two, 3, ["United States $ 1 open"]], [agency, 3, ["Reuters"]]] as [Locator, number, string[]][]) {
      await run(block);
      for (let f = 0; f < (await frameCount(block)); f++) {
        await seek(block, f);
        assert.deepEqual(await against(block), f < from ? [] : marked, `frame ${f + 1}`);
      }
    }
    await coin(two, "United States").hover();
    assert.equal(await read(two), "The $ of the United States is the US dollar. The text names the country once, so $3.20 stays undecided.");
  });
});

test("the amounts are converted row by row, after the date has gone from the text to the board", async () => {
  await onLesson(MOVING, async (_page, { converted }) => {
    const to = await before(converted, 0);
    const day = picture(converted).locator(".mo-day");
    const old = (): Promise<boolean> => day.evaluate((d) => [...d.querySelectorAll(".fl-half")].some((h) => getComputedStyle(h).opacity !== "0"));
    await to(200);
    assert.deepEqual([await picture(converted).locator(".mo-dated").textContent(), await old()], ["January 27, 2011", true], "the date is on its way");
    await to(3600);
    assert.equal(await old(), false);
  });
  await onLesson(MOVING, async (_page, { converted }) => {
    const to = await before(converted, 1);
    assert.deepEqual(await during(to, () => turning(converted)), upTo(10).map((n) => upTo(9).slice(n)));
    assert.deepEqual((await shown(converted)).map((s) => s[2]), ["49,534.13", "49,534.13", "49,534.13", "99,068.26", "99,068.26", "59,440.95", "0.99", "99,068.26", "4.95"]);
  });
});

test("a move that is cut short leaves nothing on its way, and with reduced motion there is none", async () => {
  await onLesson(MOVING, async (_page, { evidence }) => {
    await run(evidence);
    await paused(evidence);
    for (const f of [0, 1, 2]) {
      await seek(evidence, f);
      const rest = [await shown(evidence), await coins(evidence)];
      await clockButton(evidence, "step").click();
      assert.ok((await passing(evidence).count()) > 0, `a move into frame ${f + 2}`);
      await clockButton(evidence, "back").click();
      assert.deepEqual([await passing(evidence).count(), [await shown(evidence), await coins(evidence)]], [0, rest], `back from frame ${f + 2}`);
    }
  });
  await onLesson(DESK, async (page, { evidence }) => {
    await run(evidence);
    await seek(evidence, 0);
    for (const _ of [1, 2, 3]) {
      await clockButton(evidence, "step").click();
      assert.equal(await passing(evidence).count(), 0);
      assert.equal(await page.evaluate(() => document.getAnimations().filter((a) => (a.effect as KeyframeEffect).target?.closest(".mo-picture")).length), 0);
    }
  });
});

test("pointing at anything in the picture says what the server says of it, and lights what goes with it", async () => {
  await onLesson(DESK, async (page, { signs, converted }) => {
    await run(converted);
    await page.mouse.move(1, 1);
    assert.equal(await read(converted), IDLE);
    const five = "$5 is in Australian dollars, as A$50,000 is, because the text names Australia six times in four sentences and no other country with a dollar. At 0.9907 it comes to 4.95 US dollars.";
    for (const [at, want, its, row] of [
      [amountMark(converted, 8), five, { ...NONE, amounts: [8], rows: [8], coins: [1] }, [8]],
      [boardRow(converted, 8), five, { ...NONE, amounts: [8], rows: [8], coins: [1] }, [8]],
      [rowsOf(converted).nth(8), five, { ...NONE, amounts: [8], rows: [8], coins: [1] }, [8]],
      [amountMark(converted, 0), "A$50,000 is in Australian dollars: the amount says so itself. At 0.9907 it comes to 49,534.13 US dollars.", { ...NONE, amounts: [0], rows: [0], coins: [1] }, [0]],
      [nameMark(converted, 1), "“Queensland” counts for Australia, which the text names six times in four sentences.", { ...NONE, names: [1], coins: [1] }, []],
      [coin(converted, "Australia"), "The $ of Australia is the Australian dollar. The text names the country six times in four sentences, and writes A$50,000.", { amounts: upTo(9), names: upTo(6), rows: upTo(9), coins: [1] }, []],
      [coin(converted, "Canada"), "The $ of Canada is the Canadian dollar. The text does not name the country.", { ...NONE, coins: [2] }, []],
      [picture(converted).locator(".mo-mark.mo-date"), "“January 27, 2011” is the first full date in the text. The server starts looking for a rate on that day.", NONE, []],
      [picture(converted).locator(".mo-rate"), "The exact rate of 27 January 2011 is 0.9906825568797400 US dollars for one Australian dollar. The picture rounds it to 0.9907.", NONE, []],
    ] as [Locator, string, typeof NONE, number[]][]) {
      await at.hover();
      assert.deepEqual([await read(converted), await lit(converted), await litRows(rowsOf(converted))], [want, its, row]);
    }
    await page.mouse.move(1, 1);
    assert.deepEqual([await read(converted), await lit(converted)], [IDLE, NONE]);
    // By the sign alone the eight bare amounts belong to the coin of the United States.
    await run(signs);
    await coin(signs, "United States").hover();
    assert.deepEqual([await read(signs), await lit(signs)], ["The $ of the United States is the US dollar. This step reads every bare $ as one.", { ...NONE, amounts: upTo(9).slice(1), rows: upTo(9).slice(1), coins: [0] }]);
    await amountMark(signs, 1).hover();
    assert.equal(await read(signs), "$50,000 has a bare $, which this step always reads as US dollars.");
  });
});

test("an undecided amount says why it is undecided, and lights no coin", async () => {
  await onLesson(DESK, async (page, { cafe, two, agency }) => {
    for (const [block, n, want] of [
      [cafe, 0, "$5 is undecided, because no dollar amount in the text says whose dollars it means. So it is not converted."],
      [two, 1, "$3.20 is undecided, because the text also names the United States, which has a dollar of its own. So it is not converted."],
      [agency, 1, "$118 is undecided, because agencies such as Reuters may use $ for US dollars even in a story about another country. So it is not converted."],
    ] as [Locator, number, string][]) {
      await run(block);
      for (const at of [amountMark(block, n), boardRow(block, n), rowsOf(block).nth(n)]) {
        await page.mouse.move(1, 1);
        await at.hover();
        assert.deepEqual([await read(block), await lit(block)], [want, { ...NONE, amounts: [n], rows: [n] }]);
      }
    }
    await picture(agency).locator(".mo-mark.mo-agency").hover();
    assert.equal(await read(agency), "“Reuters” is an international news agency. It may use $ for US dollars even in a story about another country.");
  });
});

test("the picture is one Tab stop: Left and Right walk the text, Up and Down the coins, the rate and the board, and the table is another", async () => {
  await onLesson(DESK, async (page, { converted, evidence }) => {
    await run(converted);
    await page.mouse.move(1, 1);
    assert.equal(await tabStops(picture(converted)), 1);
    await picture(converted).focus();
    for (const [key, starts] of [
      ["ArrowRight", "“January 27, 2011” is the first full date"],
      ["ArrowRight", "“Australia” counts for Australia"],
      ["ArrowRight", "“Queensland” counts for Australia"],
      ["ArrowRight", "A$50,000 is in Australian dollars"],
      ["ArrowLeft", "“Queensland” counts for Australia"],
      ["End", "“Queensland” counts for Australia"],
      ["ArrowRight", "“Queensland” counts for Australia"],
      ["Home", "“January 27, 2011” is the first full date"],
      ["ArrowDown", "The $ of the United States is the US dollar."],
      ["ArrowDown", "The $ of Australia is the Australian dollar."],
      ["ArrowUp", "The $ of the United States is the US dollar."],
      ["ArrowUp", "The $ of the United States is the US dollar."],
    ] as [string, string][]) {
      await page.keyboard.press(key);
      assert.ok((await read(converted)).startsWith(starts), `${key} reads: ${await read(converted)}`);
    }
    for (const _ of upTo(6)) await page.keyboard.press("ArrowDown");
    assert.ok((await read(converted)).startsWith("The exact rate of 27 January 2011"), "the rate comes after the six coins");
    await page.keyboard.press("ArrowDown");
    assert.deepEqual([(await read(converted)).slice(0, 8), await lit(converted)], ["A$50,000", { ...NONE, amounts: [0], rows: [0], coins: [1] }]);
    await page.keyboard.press("Escape");
    assert.deepEqual([await read(converted), await lit(converted)], [IDLE, NONE]);
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("Tab");
    assert.equal(await read(converted), IDLE, "what the keys walked to is let go when the focus leaves");
    for (const block of [converted, evidence]) {
      await run(block);
      await walkTable(page, tableBox(block), rowsOf(block), reading(block), "amounts");
      await oneTableStop(page, tableBox(block), "amounts");
      await pictureLeft(page, picture(block).locator(".mo-paper"), tableBox(block), rowsOf(block), reading(block), "amounts");
    }
  });
});

test("an amount that a finger tapped is still read after Back, and the keys go on from it", async () => {
  await onLesson({ ...PHONE, touch: true }, async (page, { two }) => {
    await run(two);
    await amountMark(two, 1).tap();
    const reads = await read(two);
    assert.ok(reads.startsWith("$3.20 is undecided"), reads);
    await clockButton(two, "back").tap();
    assert.deepEqual([await read(two), (await lit(two)).amounts], [reads, [1]]);
    await amountMark(two, 1).tap();
    await page.keyboard.press("ArrowLeft");
    assert.ok((await read(two)).startsWith("“New York” counts for the United States"), await read(two));
  });
});

for (const [name, size] of [["a desktop", DESK], ["a phone", PHONE]] as const) {
  test(`on ${name} no word of the text moves from frame to frame, and the picture keeps its size`, async () => {
    await onLesson(size, async (_page, blocks) => {
      for (const [which, block] of Object.entries(blocks) as [keyof Blocks, Locator][]) {
        await run(block);
        const seen = new Set<string>();
        for (let f = 0; f < (await frameCount(block)); f++) {
          await seek(block, f);
          seen.add(await picture(block).evaluate((p) => {
            const box = p.getBoundingClientRect();
            const places = [...p.querySelectorAll(".mo-mark, .mo-paper p, .mo-coin, .mo-row")].map((e) => {
              const b = e.getBoundingClientRect();
              return [b.left - box.left, b.top - box.top].map(Math.round).join();
            });
            return `${box.width} by ${box.height}: ${places.join(" ")}`;
          }));
        }
        assert.equal(seen.size, 1, `${which}: ${[...seen].join("\n")}`);
      }
    });
  });

  test(`on ${name} the text, the coins and the board stay inside the picture, with long amounts too`, async () => {
    await onLesson(size, async (_page, { converted, cafe, agency }) => {
      const outside = (block: Locator): Promise<string[]> =>
        picture(block).evaluate((p) => {
          const box = p.getBoundingClientRect();
          const out = [...p.querySelectorAll(".mo-paper, .mo-mark, .mo-coin, .mo-land, .mo-board, .mo-words, .fl-cell")].flatMap((e) => {
            const [b, at] = [e.getBoundingClientRect(), e.closest(".mo-paper, .mo-board")?.getBoundingClientRect() ?? box];
            return b.width > 0 && (b.left < Math.max(at.left, box.left) - 1 || b.right > Math.min(at.right, box.right) + 1) ? [`${e.getAttribute("class")} ${e.textContent}`] : [];
          });
          const discs = [...p.querySelectorAll(".mo-disc")].map((d) => d.getBoundingClientRect());
          return out.concat(discs.flatMap((a, i) => (discs.some((b, k) => k > i && b.left < a.right && a.left < b.right && b.top < a.bottom && a.top < b.bottom) ? [`the coin ${i + 1} lies on another`] : [])));
        });
      await run(converted);
      assert.deepEqual(await outside(converted), []);
      await runWith(converted, { target: "Korean won (KRW)" });
      assert.deepEqual(await outside(converted), []);
      await runWith(cafe, { text: "The work starts in Perth. A bank in Sydney pays A$12,345,678,901.23 for it, and $98,765,432,109.87 for the bridge.", target: "Korean won (KRW)", date: "2026-12-24" });
      assert.deepEqual([(await shown(cafe)).map((s) => s[3]), await outside(cafe)], [["known", "known"], []]);
      await runWith(agency, { text: "Japan's Sony and Canada's Orex of Ottawa, both big in Tokyo and Osaka, agreed on C$20 million. The bonus is $4 million." });
      assert.deepEqual([(await coins(agency)).length, await outside(agency)], [7, []]);
    });
  });
}
