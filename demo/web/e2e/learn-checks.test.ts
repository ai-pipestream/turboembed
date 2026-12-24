// The lesson "Find, score and mask PII", its two `run checks` blocks, in
// a real browser against the runner's own server: how the lesson opens,
// what a run sends, the sum of each number in the picture and in the
// table, the hand that every digit moves on, and what a reader can point
// at. pii-page.ts has what these tests share with learn-pii.test.ts. A
// tap is held in learn-taps.test.ts too, as in every lesson.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator } from "playwright";
import { boxes, clockButton, counter, firstScreen, htmlTable, litRows, narrations, oneTableStop, options, outsideBlocks, press, run, seek, shownCommand, status, tabStops, walkTable, widths } from "./lesson-page.js";
import { answerTo, asked, byHand, DESK, FIND, LESSON, onLesson, PHONE, picture, read, reading, rowsOf, tableBox, textOf } from "./pii-page.js";

const IDLE = "Point at a digit to turn its dial back to it.";
const [CARD, BOOKING] = ["4111 1111 1111 1111", "4111 1111 1111 1112"];
const [IBAN, DNI] = ["GB82 WEST 1234 5698 7654 32", "12345678Z"];

const num = (block: Locator, n: number): Locator => picture(block).locator(`.cd-num[data-num="${n}"]`);
const digit = (block: Locator, n: number, i: number): Locator => num(block, n).locator(`.cd-mark[data-mark="${i}"]`);
/** What each dial shows: the number in its middle, and the mark that its hand is at. */
const dials = (block: Locator): Promise<[string, number][]> =>
  picture(block).locator(".cd-dial").evaluateAll((all) =>
    all.map((d): [string, number] => {
      const turned = /rotate\(([\d.]+)\)/.exec(d.querySelector(".cd-hand")?.getAttribute("transform") ?? "")?.[1];
      return [d.querySelector(".cd-middle")?.textContent ?? "", Math.round((Number(turned) / 360) * d.querySelectorAll(".cd-tick").length)];
    }),
  );
/** The texts of `what` that can be seen, number by number. */
const seen = (block: Locator, what: string): Promise<string[][]> =>
  picture(block).locator(".cd-num").evaluateAll((all, what) => all.map((n) => [...n.querySelectorAll(what)].filter((e) => getComputedStyle(e).visibility === "visible").map((e) => e.textContent ?? "")), what);
/** The digits that are marked as read, as `number.digit`. */
const main = (block: Locator): Promise<string[]> => picture(block).locator(".cd-mark.main").evaluateAll((all) => all.map((m) => `${m.closest("[data-num]")?.getAttribute("data-num")}.${m.getAttribute("data-mark")}`));

test("the lesson has two blocks with dials and two with a letter, and its first command has the first block's text", () => {
  assert.deepEqual(LESSON.runs.map((r) => r.name), ["checks", "checks", "pii", "pii"]);
  const [checks] = LESSON.fences("Optional: run it from a terminal", "sh").map((command) => options(command.replaceAll("\\\n", " ").split(" -- ")[1]));
  assert.deepEqual(checks, [["text", textOf(0)]]);
});

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`every block of the lesson runs, with no error and no sideways scroll (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, { cards, bank, letter, masked }) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Find, score and mask PII");
        for (const block of [cards, bank, letter, masked]) await run(block);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
        assert.deepEqual(await outsideBlocks(page), []);
      });
    });
  }
}

test("the first Run button is on the first screen at 1280 by 800", async () => {
  await onLesson({ width: 1280, height: 800 }, async (page, { cards }) => {
    const at = await firstScreen(page, cards);
    assert.equal(at.scrollY, 0);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
  });
});

test("a run sends the text with the one step that finds PII, and the command under the block passes the same text", async () => {
  await onLesson(DESK, async (page, { cards }) => {
    const requests = asked(page);
    assert.equal(await cards.getAttribute("data-turbo-live"), "on", "this block needs no model");
    await run(cards);
    assert.deepEqual(requests().map((r) => [r.text, r.steps, r.model]), [[textOf(0), [FIND], ""]]);
    await boxes(cards).fill(`Card: ${CARD}\nand 12345678-Z`);
    await run(cards);
    assert.equal(requests()[1].text, `Card: ${CARD}\nand 12345678-Z`);
    assert.deepEqual((await htmlTable(tableBox(cards))).map((r) => [r[0], r[4]]), [[CARD, "card"], ["12345678-Z", "es-dni"]]);
    const command = await shownCommand(cards);
    assert.ok(command.startsWith("cargo run -p turbo-manual-examples --example checks -- "), command);
    assert.deepEqual(options(command.split(" -- ")[1]), [["text", `Card: ${CARD}`], ["text", "and 12345678-Z"]]);
  });
});

test("the digits of the two card numbers add up to 30 and 31, and only the first number is reported", async () => {
  await onLesson(DESK, async (_page, { cards }) => {
    await run(cards);
    assert.equal(await counter(cards).textContent(), "Frame 4 of 4", "reduced motion opens on the last frame");
    assert.deepEqual(await narrations(cards), [
      "Two numbers in the text look like card numbers: both have 16 digits and start with 4.",
      "From the right, every second digit counts double: 4 becomes 8 and 1 becomes 2.",
      "Now add up the row. Each digit moves the hand on by its value, and after 9 comes 0 again. The sums are 30 and 31.",
      "30 is a multiple of 10, and 31 is not. The server reports one card number.",
    ]);
    // What each digit counts is what the lesson's program prints.
    const [printed] = LESSON.fences("Optional: run it from a terminal", "text");
    const sums = [...printed.matchAll(/^ {2}([\d+]+) = (\d+)/gm)].map((m) => [m[1].split("+"), m[2]] as const);
    assert.deepEqual(sums.map((s) => s[1]), ["30", "31"]);
    const sizes = new Set<string>();
    for (let f = 0; f < 4; f++) {
      await seek(cards, f);
      assert.deepEqual(await seen(cards, ".cd-times"), f > 0 ? [Array(8).fill("×2"), Array(8).fill("×2")] : [[], []], `what counts double in frame ${f + 1}`);
      assert.deepEqual(await seen(cards, ".cd-counts"), f > 0 ? sums.map((s) => s[0]) : [[], []], `what is counted in frame ${f + 1}`);
      assert.deepEqual(await dials(cards), f > 1 ? [["30", 0], ["31", 1]] : [["", 0], ["", 0]], `the dials in frame ${f + 1}`);
      assert.deepEqual(await seen(cards, ".cd-told"), f > 2 ? [["reported as card"], ["not reported"]] : [[], []], `what the server says in frame ${f + 1}`);
      const box = await picture(cards).boundingBox();
      sizes.add(`${box?.width} by ${box?.height}`);
    }
    assert.equal(sizes.size, 1, `the picture keeps its size: ${[...sizes].join(", ")}`);
    assert.deepEqual(await htmlTable(tableBox(cards)), [
      [CARD, sums[0][0].join(" + "), "30", "a multiple of 10", "card"],
      [BOOKING, sums[1][0].join(" + "), "31", "a multiple of 10", "nothing"],
    ]);
    assert.deepEqual(await picture(cards).locator(".cd-before").allTextContents(), ["The card is", "The booking number is"]);
  });
});

test("both hands turn in step up to the last digit, and the last digit takes them apart", async () => {
  LESSON.says("Each digit moves the hand of its dial. The two hands turn in step, up to the very last digit. It takes the first hand to 0 and the second one a step too far.");
  await onLesson({ ...DESK, reducedMotion: "no-preference" }, async (_page, { cards }) => {
    await run(cards);
    if ((await clockButton(cards, "play").textContent()) === "Pause") await clockButton(cards, "play").click();
    await seek(cards, 1);
    const to = await byHand(cards);
    const shown: [string, string][] = [];
    for (let ms = 0; ms <= 3600; ms += 40) {
      await to(ms);
      const [[a], [b]] = await dials(cards);
      if (a !== shown.at(-1)?.[0] || b !== shown.at(-1)?.[1]) shown.push([a, b]);
    }
    // The sums on the way: 8, then a 1 and a 2 in turn.
    const steps = Array.from({ length: 15 }, (_, i) => String(8 + Math.ceil(i / 2) + 2 * Math.floor(i / 2)));
    assert.deepEqual(shown, [["0", "0"], ...steps.map((s) => [s, s]), ["30", "31"]]);
    assert.deepEqual(await dials(cards), [["30", 0], ["31", 1]]);
    assert.equal(await picture(cards).locator(".cd-flying").count(), 32, "each digit has flown to its dial");
  });
  await onLesson({ ...DESK, reducedMotion: "no-preference" }, async (_page, { cards }) => {
    await run(cards);
    if ((await clockButton(cards, "play").textContent()) === "Pause") await clockButton(cards, "play").click();
    // A move that is cut short leaves nothing on its way.
    await seek(cards, 1);
    await clockButton(cards, "step").click();
    assert.ok((await picture(cards).locator(".cd-flying").count()) > 0);
    await clockButton(cards, "back").click();
    assert.deepEqual([await picture(cards).locator(".cd-flying").count(), await dials(cards)], [0, [["", 0], ["", 0]]]);
  });
});

test("an IBAN leaves 1 and a DNI the place of its own letter", async () => {
  await onLesson(DESK, async (_page, { bank }) => {
    await run(bank);
    assert.deepEqual(await narrations(bank), [
      "One number in the text looks like an IBAN, and one like a DNI.",
      "In an IBAN, the first four characters go to the end.",
      "Then its letters become numbers: A is 10, B is 11, and so on up to Z, which is 35. That makes one number with 28 digits.",
      "Divide it by 97, digit by digit, as in long division. The hand shows what is left each time. At the end that is 1.",
      "Divide the 8 digits of the DNI by 23. That leaves 14, and at 14 the dial has the letter Z.",
      "An IBAN has to leave 1, and this one does. The DNI has to end in Z, and it does. The server reports an IBAN and a DNI.",
    ]);
    assert.deepEqual(await htmlTable(tableBox(bank)), [
      [IBAN, "3214282912345698765432161182 divided by 97", "1 left", "1 left", "iban"],
      [DNI, "12345678 divided by 23", "14 left", "14 left, for the letter Z", "es-dni"],
    ]);
    // The groups of the IBAN from left to right and line by line, as they are read.
    const groups = (): Promise<string> =>
      num(bank, 0).locator(".cd-group").evaluateAll((all) =>
        all
          .map((g) => ({ text: [...g.querySelectorAll(".cd-written")].map((w) => w.textContent).join(""), box: g.getBoundingClientRect() }))
          .sort((a, b) => a.box.top - b.box.top || a.box.left - b.box.left)
          .map((g) => g.text)
          .join(" "),
      );
    const want: [string, [string, number][]][] = [
      [IBAN, [["", 0], ["", 0]]],
      ["WEST 1234 5698 7654 32 GB82", [["", 0], ["", 0]]],
      ["WEST 1234 5698 7654 32 GB82", [["", 0], ["", 0]]],
      ["WEST 1234 5698 7654 32 GB82", [["1", 1], ["", 0]]],
      ["WEST 1234 5698 7654 32 GB82", [["1", 1], ["14", 14]]],
      ["WEST 1234 5698 7654 32 GB82", [["1", 1], ["14", 14]]],
    ];
    for (const [f, [order, its]] of want.entries()) {
      await seek(bank, f);
      assert.deepEqual([await groups(), await dials(bank)], [order, its], `frame ${f + 1}`);
    }
    // The letters as numbers, under the letters they stand for.
    assert.deepEqual((await seen(bank, ".cd-counts"))[0].slice(0, 8), ["16", "11", "8", "2", "32", "14", "28", "29"]);
    assert.deepEqual(await num(bank, 1).locator(".cd-name").allTextContents(), [..."TRWAGMYFPDXBNJZSQVHLCKE"]);
    assert.deepEqual(await picture(bank).locator(".cd-name.wants").allTextContents(), ["1", "Z"]);
  });
});

test("pointing at a digit turns the dial back to it", async () => {
  await onLesson(DESK, async (page, { cards, bank }) => {
    await run(cards);
    await page.mouse.move(1, 1);
    assert.equal(await read(cards), IDLE);
    const says: [number, number, string, [string, number][]][] = [
      [0, 0, "“4” is digit 16 from the right and counts double, 8. The sum so far is 8.", [["8", 8], ["31", 1]]],
      [1, 14, "“1” is digit 2 from the right and counts double, 2. The sum so far is 29.", [["30", 0], ["29", 9]]],
      [0, 13, "“1” is digit 3 from the right and adds 1. The sum so far is 27.", [["27", 7], ["31", 1]]],
      [0, 15, "“1” is the check digit. It takes the sum from 29 to 30.", [["30", 0], ["31", 1]]],
      [1, 15, "“2” is the check digit. It takes the sum from 29 to 31.", [["30", 0], ["31", 1]]],
    ];
    for (const [n, i, want, hands] of says) {
      await digit(cards, n, i).hover();
      assert.deepEqual([await read(cards), await dials(cards), await main(cards), await litRows(rowsOf(cards))], [want, hands, [`${n}.${i}`], [n]]);
    }
    // Beside the digits, and in the table, it is the whole number that is read.
    await num(cards, 1).locator(".cd-dial").hover();
    assert.deepEqual([await read(cards), await main(cards)], [`“${BOOKING}”: the sum is 31. The server doesn't report it.`, []]);
    await rowsOf(cards).nth(0).hover();
    assert.equal(await read(cards), `“${CARD}”: the sum is 30. The server reports it as card.`);
    await page.mouse.move(1, 1);
    assert.deepEqual([await read(cards), await dials(cards)], [IDLE, [["30", 0], ["31", 1]]]);
    // In a frame before the sum too, and the frame is as it was when the pointer goes.
    await seek(cards, 0);
    await digit(cards, 0, 2).hover();
    assert.deepEqual(await dials(cards), [["11", 1], ["", 0]]);
    await page.mouse.move(1, 1);
    assert.deepEqual(await dials(cards), [["", 0], ["", 0]]);

    await run(bank);
    // W, the first of the IBAN to be read, and the two digits of its 32.
    await digit(bank, 0, 4).hover();
    assert.deepEqual([await read(bank), (await dials(bank))[0]], ["“W” stands for 32: after it, 32 is left.", ["32", 32]]);
    await digit(bank, 0, 3).hover();
    assert.equal(await read(bank), "“2”: after it, 1 is left.");
    await digit(bank, 1, 8).hover();
    assert.equal(await read(bank), "“Z” is the letter at 14 on the dial, and 14 is what the division leaves.");
    await rowsOf(bank).nth(1).hover();
    assert.equal(await read(bank), `“${DNI}”: divided by 23 it leaves 14. The server reports it as es-dni.`);
  });
});

test("the picture is one Tab stop whose keys walk the digits, and the table is another", async () => {
  await onLesson(DESK, async (page, { cards }) => {
    await boxes(cards).fill(`${CARD}, ${IBAN}, ${DNI}`);
    await run(cards);
    await page.mouse.move(1, 1);
    assert.equal(await tabStops(picture(cards)), 1);
    await picture(cards).focus();
    // An IBAN is read from its fifth character on, and its first four come last.
    for (const [key, want] of [["ArrowRight", "0.0"], ["ArrowRight", "0.1"], ["ArrowDown", "1.5"], ["ArrowLeft", "1.4"], ["ArrowDown", "2.0"], ["End", "2.8"], ["ArrowRight", "2.8"], ["Home", "0.0"], ["ArrowLeft", "0.0"], ["Escape", undefined]] as [string, string | undefined][]) {
      await page.keyboard.press(key);
      assert.deepEqual(await main(cards), want ? [want] : [], key);
    }
    assert.equal(await read(cards), IDLE);
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("Tab");
    assert.deepEqual([await main(cards), await read(cards)], [[], IDLE], "a digit that the keys walked to is let go when the focus leaves");
    await walkTable(page, tableBox(cards), rowsOf(cards), reading(cards), "numbers");
    await oneTableStop(page, tableBox(cards), "numbers");
    // With the pointer at rest on a digit, the table's keys still read their row.
    await digit(cards, 0, 3).hover();
    await tableBox(cards).focus();
    await page.keyboard.press("End");
    assert.deepEqual([await read(cards), await litRows(rowsOf(cards))], [`“${DNI}”: divided by 23 it leaves 14. The server reports it as es-dni.`, [2]]);
  });
});

test("a digit that a finger tapped is still read after Back, and the keys go on from it", async () => {
  await onLesson({ ...PHONE, touch: true }, async (page, { cards }) => {
    await run(cards);
    await digit(cards, 1, 4).tap();
    const reads = await read(cards);
    assert.ok(reads.startsWith("“1” is digit 12 from the right"), reads);
    await clockButton(cards, "back").tap();
    assert.deepEqual([await read(cards), await main(cards)], [reads, ["1.4"]]);
    await digit(cards, 1, 4).tap();
    await page.keyboard.press("ArrowRight");
    assert.deepEqual(await main(cards), ["1.5"]);
  });
});

test("a double with two digits is added up again, and a wrong number stops the hand somewhere else", async () => {
  await onLesson(DESK, async (_page, { cards }) => {
    // The card number that the lesson gives the reader to try.
    LESSON.says("`4012 8888 8888 1881` in the first example. Watch what happens to the 8s before they are added up.");
    await answerTo(cards, "4012 8888 8888 1881");
    const says = await narrations(cards);
    assert.equal(says.length, 5);
    assert.equal(says[2], "A double with two digits is added up again: 16 becomes 1 + 6 = 7.");
    await seek(cards, 1);
    assert.deepEqual((await seen(cards, ".cd-long"))[0], Array(5).fill("16"), "the five 8s that count double");
    await seek(cards, 2);
    assert.deepEqual([(await seen(cards, ".cd-long"))[0], (await seen(cards, ".cd-short"))[0].join("")], [[], "8022787878782871"]);
    await seek(cards, 4);
    assert.deepEqual(await dials(cards), [["90", 0]]);

    await answerTo(cards, "GB83 WEST 1234 5698 7654 32 and 12345678A");
    assert.equal((await narrations(cards)).at(-1), "An IBAN has to leave 1, and this one leaves 2. The DNI has to end in Z, but it ends in A. The server reports no IBAN and no DNI, but it reports “5698 7654 32” as a phone number.");
    assert.deepEqual([await dials(cards), await seen(cards, ".cd-told")], [[["2", 2], ["14", 14]], [["a part is reported as phone"], ["not reported"]]]);
    assert.deepEqual((await htmlTable(tableBox(cards))).map((r) => r.slice(2)), [["2 left", "1 left", "phone: 5698 7654 32"], ["14 left", "3 left, for the letter A", "nothing"]]);
  });
});

test("a text with no such number says so, and one with too many is refused in words", async () => {
  await onLesson(DESK, async (_page, { cards }) => {
    const none = await answerTo(cards, "Call +44 20 7946 0958 and ask for room 4111.");
    assert.equal(none, "No number in the text looks like a card number, an IBAN or a Spanish DNI, so there is nothing to add up.");
    assert.ok(((await status(cards).textContent()) ?? "").startsWith("Answered in "));
    await answerTo(cards, `${CARD}, ${BOOKING}, ${IBAN}, ${DNI}`);
    const many = (await status(cards).textContent()) ?? "";
    assert.ok(many.includes("the text has 4 numbers to check, and this block draws at most 3"), many);
    await boxes(cards).fill(`${CARD}, ${BOOKING}, ${DNI}`);
    await press(cards);
    assert.equal(await picture(cards).locator(".cd-num").count(), 3);
  });
});

test("on a phone every digit and dial is inside the picture", async () => {
  await onLesson(PHONE, async (_page, { cards, bank }) => {
    for (const block of [cards, bank]) {
      await run(block);
      const out = await picture(block).evaluate((p) => {
        const box = p.getBoundingClientRect();
        return [...p.querySelectorAll(".cd-mark, .cd-dial, .cd-told, .cd-before")].filter((e) => {
          const b = e.getBoundingClientRect();
          return b.left < box.left - 1 || b.right > box.right + 1;
        }).map((e) => `${e.getAttribute("class")} ${e.textContent}`);
      });
      assert.deepEqual(out, []);
    }
  });
});
