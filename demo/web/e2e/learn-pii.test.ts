// The lesson "Find, score and mask PII", its two `run pii` blocks, in a
// real browser: what a run sends, how the letter's PII lights up and adds
// up to a score, what each mask leaves of it, what a reader can point at,
// and what the lesson tells the reader to try. pii-page.ts has what these
// tests share with learn-checks.test.ts. One server of their own sends no
// masked text back, which is an option of the server.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Locator, type Page } from "playwright";
import type { AnalyzePipelineRequest } from "../src/gen/turbo_analysis_pb.js";
import { boxes, clockButton, counter, htmlTable, litRows, narrations, oneTableStop, open, openLesson, options, pictureLeft, run, seek, shownCommand, status, tabStops, walkTable } from "./lesson-page.js";
import { answerTo, asked, byHand, DESK, FIND, LESSON, onLesson, PATH, PHONE, picture, read, reading, REWRITE, rowsOf, SCORE, tableBox, textOf } from "./pii-page.js";
import { Stack } from "./stack.js";

const IDLE = "Point at a piece of PII, or at a row, to see how the server knows it.";
const LETTER = textOf(2);
/** The six pieces of the letter, in its order. */
const PIECES = ["+44 20 7946 0958", "fogg@example.com", "4111 1111 1111 1111", "GB82 WEST 1234 5698 7654 32", "123456789", "7 Savile Row"];
/** The letter with these in the place of its pieces. */
const withPieces = (now: readonly string[]): string => PIECES.reduce((text, piece, i) => text.replace(piece, now[i]), LETTER);
const STARS = ["+** ** **** ****", "****@*******.***", "**** **** **** ****", "**** **** **** **** **** **", "*********", "* ****** ***"];
const NAMED = ["[PHONE-1]", "[EMAIL-1]", "[CARD-1]", "[IBAN-1]", "[PASSPORT-NUMBER-1]", "[STREET-ADDRESS-1]"];

const mask = (block: Locator): Locator => block.locator("label.turbo-pick", { hasText: "Replace the PII with" }).locator("select");
const piece = (block: Locator, n: number): Locator => picture(block).locator(`.pi-was .pi-piece[data-piece="${n}"]`);
const row = (block: Locator, n: number): Locator => picture(block).locator(`.pi-row[data-row="${n}"]`);
/** The pieces that are lit now, by their place. */
const lit = (block: Locator): Promise<number[]> => picture(block).locator(".pi-was .pi-piece.lit").evaluateAll((all) => all.map((p) => Number(p.getAttribute("data-piece"))));

/** The letter as a reader sees it: the characters that can be seen, whatever layer they are in. */
const letterOf = (block: Locator): Promise<string> =>
  picture(block).locator(".pi-letter").evaluate((letter) => {
    const walk = (n: Node): string => {
      if (n instanceof Text) return n.data;
      if (!(n instanceof Element) || n.classList.contains("pi-scan")) return "";
      const style = getComputedStyle(n);
      if (style.display === "none" || style.opacity === "0") return "";
      return [...n.childNodes].map((c) => (c instanceof Text && style.visibility !== "visible" ? "" : walk(c))).join("");
    };
    return walk(letter);
  });
/** What the rows under the letter say: the points of each kind, the score and its level. */
const scored = (block: Locator): Promise<string[]> => picture(block).locator(".pi-row").evaluateAll((all) => all.map((r) => (r.classList.contains("pi-total") ? `${r.querySelector(".pi-points")?.textContent} ${r.getAttribute("data-level")}` : (r.querySelector(".pi-points")?.textContent ?? ""))));
const paused = async (block: Locator): Promise<void> => {
  if ((await clockButton(block, "play").textContent()) === "Pause") await clockButton(block, "play").click();
};

const POINTS = ["1.61", "1.61", "9.26", "4.63", "8.88", "1.61"];
const NO_POINTS = [...POINTS.map(() => "0"), "0 none"];

test("both blocks have the same letter, and the lesson's second command has its sentence with the card and the IBAN", () => {
  assert.equal(textOf(3), LETTER);
  assert.deepEqual([LESSON.runs[2].lines.get("mask"), LESSON.runs[3].lines.get("mask")], [undefined, ["last-four"]]);
  const [, command] = LESSON.fences("Optional: run it from a terminal", "sh").map((c) => new Map(options(c.replaceAll("\\\n", " ").split(" -- ")[1])));
  assert.equal(command.get("mask"), "placeholders");
  assert.ok(LETTER.includes(` ${command.get("text")} `), command.get("text"));
});

test("without a mask a run is one call, and with one a second call scores the new text", async () => {
  await onLesson(DESK, async (page, { letter, masked }) => {
    const requests = asked(page);
    const last = (n: number): AnalyzePipelineRequest[] => requests().slice(-n);
    await run(letter);
    assert.deepEqual(requests().map((r) => [r.text, r.steps, r.piiRedaction, r.model]), [[LETTER, [FIND, SCORE], undefined, ""]]);
    await run(masked);
    assert.equal(requests().length, 3);
    assert.deepEqual(last(2).map((r) => [r.text, r.steps]), [[LETTER, [FIND, SCORE, REWRITE]], [withPieces([...STARS.slice(0, 2), "**** **** **** 1111", ...STARS.slice(3)]), [FIND, SCORE]]]);
    assert.equal(last(2)[0].piiOutput?.rewrittenText, true);
    // The first block can mask too, and its command has the mask that was chosen.
    await mask(letter).selectOption("placeholders");
    await run(letter);
    assert.deepEqual(last(2).map((r) => r.text), [LETTER, withPieces(NAMED)]);
    const command = await shownCommand(letter);
    assert.ok(command.startsWith("cargo run -p turbo-manual-examples --example pii -- "), command);
    assert.deepEqual(options(command.split(" -- ")[1]), [["text", LETTER], ["mask", "placeholders"]]);
  });
});

test("the letter's six pieces are named by how the server knows them, and their points add up to 27.61", async () => {
  await onLesson(DESK, async (_page, { letter }) => {
    await run(letter);
    assert.equal(await counter(letter).textContent(), "Frame 6 of 6", "reduced motion opens on the last frame");
    assert.deepEqual(await narrations(letter), [
      "The text has 370 characters. The server reads it with a set of rules, and no model is needed.",
      "The rules find six pieces of PII: a phone number, an e-mail address, a card number, an IBAN, a passport number and a street address.",
      "The card number and the IBAN have check digits, and they are right. “4111 1111 1111 1112” looks like a card number too, but its check digit doesn't fit, so the server leaves it alone.",
      "“123456789” alone could be anything. The label “passport number” says what it is, and the server reports a passport number.",
      "The server knows the phone number, the e-mail address and the street address by their format alone.",
      "Each kind adds points, from 1.61 for the street address to 9.26 for the card number. Together they make a score of 27.61, and 9 or more is critical.",
    ]);
    assert.deepEqual(await piece(letter, 0).evaluate((p) => [...(p.parentElement?.querySelectorAll(".pi-piece") ?? [])].map((e) => e.textContent)), PIECES);
    const sizes = new Set<string>();
    for (const [f, its] of [[0, []], [1, [0, 1, 2, 3, 4, 5]], [2, [2, 3]], [3, [4]], [4, [0, 1, 5]], [5, [0, 1, 2, 3, 4, 5]]] as [number, number[]][]) {
      await seek(letter, f);
      const root = picture(letter);
      const found = (await root.getAttribute("data-found")) !== null;
      assert.deepEqual([found, found ? await lit(letter) : []], [f > 0, its], `the pieces lit in frame ${f + 1}`);
      assert.deepEqual(await scored(letter), f < 5 ? NO_POINTS : [...POINTS, "27.61 critical"], `the points in frame ${f + 1}`);
      assert.equal(await root.evaluate((r) => r.classList.contains("pi-refused")), f === 2, "the booking number is marked in the frame that speaks of it");
      assert.equal(await letterOf(letter), LETTER, "the letter is the same in every frame");
      const box = await root.boundingBox();
      sizes.add(`${box?.width} by ${box?.height}`);
    }
    assert.equal(sizes.size, 1, `the picture keeps its size: ${[...sizes].join(", ")}`);
    assert.deepEqual(await htmlTable(tableBox(letter)), [
      [PIECES[0], "phone", "format only", "medium, 2", "0.75", "1.61"],
      [PIECES[1], "email", "format only", "medium, 2", "0.75", "1.61"],
      [PIECES[2], "card", "check digit", "critical, 10", "0.9", "9.26"],
      [PIECES[3], "iban", "check digits", "high, 5", "0.9", "4.63"],
      [PIECES[4], "passport-number", "label", "critical, 10", "0.85", "8.88"],
      [PIECES[5], "street-address", "format only", "medium, 2", "0.75", "1.61"],
      ["score", "critical", "27.61"],
    ]);
    // The severities and their weights are the ones of the lesson's table.
    const weights = new Map(LESSON.table("How bad is a leak?").map(([severity, weight]) => [severity, weight]));
    for (const r of (await htmlTable(tableBox(letter))).slice(0, 6)) assert.equal(weights.get(r[3].split(", ")[0]), r[3].split(", ")[1]);
  });
});

test("the light finds the pieces one after another, and the bars add up without a jump", async () => {
  await onLesson({ ...DESK, reducedMotion: "no-preference" }, async (_page, { letter }) => {
    await run(letter);
    await paused(letter);
    await seek(letter, 0);
    const to = await byHand(letter);
    const seen: number[][] = [];
    const rows: number[] = [];
    for (let ms = 0; ms <= 3200; ms += 40) {
      await to(ms);
      const [now, shown] = await picture(letter).evaluate((p) => [
        [...p.querySelectorAll(".pi-was .pi-piece")].flatMap((e, i) => (/[ ,]0\)$/.test(getComputedStyle(e).backgroundColor) ? [] : [i])),
        [...p.querySelectorAll(".pi-row:not(.pi-total)")].filter((r) => getComputedStyle(r).opacity !== "0").length,
      ] as const);
      if (now.length !== seen.at(-1)?.length) seen.push([...now]);
      if (shown !== rows.at(-1)) rows.push(shown);
    }
    assert.deepEqual(seen, [[], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]], "the pieces light up in the order of the text");
    assert.deepEqual(rows, [0, 1, 2, 3, 4, 5, 6], "and each has its row when it does");
  });
  await onLesson({ ...DESK, reducedMotion: "no-preference" }, async (_page, { letter }) => {
    await run(letter);
    await paused(letter);
    await seek(letter, 4);
    const to = await byHand(letter);
    let before = 0;
    const levels = new Set<string>();
    for (let ms = 0; ms <= 3200; ms += 40) {
      await to(ms);
      const its = await scored(letter);
      const [sum, level] = (its.at(-1) ?? "").split(" ");
      const parts = its.slice(0, -1).reduce((s, p) => s + Number(p), 0);
      assert.ok(Number(sum) >= before && Math.abs(parts - Number(sum)) < 0.04, `the score is ${sum} after ${ms} ms, it was ${before}, and its parts make ${parts.toFixed(2)}`);
      const [from] = [[9, "critical"], [6, "high"], [3, "medium"], [0.005, "low"], [0, "none"]].filter(([least]) => Number(sum) >= Number(least));
      assert.equal(level, from[1], `the level of ${sum}`);
      levels.add(level);
      before = Number(sum);
    }
    assert.deepEqual([[...levels], await scored(letter)], [["none", "low", "medium", "high", "critical"], [...POINTS, "27.61 critical"]]);
  });
});

test("each mask leaves what the lesson says of the letter", async () => {
  LESSON.says("Spaces stay, and so do characters such as + and @. You can still see that there was a phone number and an e-mail address, and even how long they were in bytes. Each byte of a masked letter gets a star, so the *ß* in *Lindenstraße* gets two. The card keeps its last four digits");
  LESSON.says("Now the card is `[CARD-1]`.");
  const last = "Now the server reads the new text. It finds nothing, and the score is 0.";
  await onLesson(DESK, async (_page, { masked }) => {
    assert.equal(await mask(masked).inputValue(), "last-four");
    for (const [name, now, rule] of [
      ["last-four", [...STARS.slice(0, 2), "**** **** **** 1111", ...STARS.slice(3)], "Stars cover the letters and digits of the PII, but the last four digits of a card number stay."],
      ["stars", STARS, "Stars cover the letters and digits of the PII. Spaces stay, and so do characters such as + and @."],
      ["placeholders", NAMED, "Each piece of PII becomes a placeholder: its kind and a number."],
    ] as [string, string[], string][]) {
      await mask(masked).selectOption(name);
      await run(masked);
      assert.deepEqual(await narrations(masked), ["The server finds six pieces of PII in the text. The score is 27.61.", rule, last], name);
      const [sizes, letters, scores] = [new Set<string>(), [] as string[], [] as string[][]];
      for (let f = 0; f < 3; f++) {
        await seek(masked, f);
        letters.push(await letterOf(masked));
        scores.push(await scored(masked));
        const box = await picture(masked).boundingBox();
        sizes.add(`${box?.width} by ${box?.height}`);
      }
      assert.deepEqual(letters, [LETTER, withPieces(now), withPieces(now)], name);
      assert.deepEqual(scores, [[...POINTS, "27.61 critical"], [...POINTS, "27.61 critical"], NO_POINTS], name);
      assert.equal(sizes.size, 1, `${name}: the picture keeps its size: ${[...sizes].join(", ")}`);
      assert.deepEqual(await htmlTable(tableBox(masked)), PIECES.map((was, i) => [was, ["phone", "email", "card", "iban", "passport-number", "street-address"][i], now[i], POINTS[i]]).concat([["score", "critical, then none", "27.61, then 0"]]), name);
    }
  });
});

test("what is masked changes in its place, or closes up and leaves nothing behind", async () => {
  await onLesson({ ...DESK, reducedMotion: "no-preference" }, async (_page, { masked }) => {
    /** Where the words between the pieces are. */
    const places = (layer: string): Promise<string[]> => picture(masked).locator(`${layer} > .pi-word`).evaluateAll((all) => all.map((w) => `${w.textContent} ${Math.round(w.getBoundingClientRect().left)} ${Math.round(w.getBoundingClientRect().top)}`));
    await run(masked);
    await paused(masked);
    await seek(masked, 0);
    const before = await places(".pi-was");
    await byHand(masked).then((to) => to(5000));
    assert.deepEqual(await places(".pi-was"), before, "the stars take the places of the characters, and no word moves");
    assert.equal(await letterOf(masked), withPieces([...STARS.slice(0, 2), "**** **** **** 1111", ...STARS.slice(3)]));
  });
  await onLesson({ ...DESK, reducedMotion: "no-preference" }, async (_page, { masked }) => {
    await mask(masked).selectOption("placeholders");
    await run(masked);
    await paused(masked);
    await seek(masked, 0);
    await clockButton(masked, "step").click();
    assert.ok((await picture(masked).locator(".pi-gone").count()) > 0, "copies of the words that go are on their way");
    await clockButton(masked, "back").click();
    assert.deepEqual([await picture(masked).locator(".pi-gone").count(), await letterOf(masked)], [0, LETTER], "a move cut short leaves none of them");
    await seek(masked, 2);
    assert.deepEqual([await picture(masked).locator(".pi-gone").count(), await letterOf(masked)], [0, withPieces(NAMED)]);
  });
});

test("pointing at a piece or at a row says how the server knows it and how its points come about", async () => {
  await onLesson(DESK, async (page, { letter, masked }) => {
    await run(letter);
    await page.mouse.move(1, 1);
    assert.equal(await read(letter), IDLE);
    for (const [at, want, its] of [
      [piece(letter, 2), "“4111 1111 1111 1111” is a card number. Its check digit is right.", [2]],
      [piece(letter, 4), "“123456789” is a passport number. The server knows it by the label “passport number”.", [4]],
      [piece(letter, 5), "“7 Savile Row” is a street address. The server knows it by its format alone.", [5]],
      [row(letter, 2), "Card number: one is found, which counts 0.9. The severity is critical, which weighs 10. 10 × log₂(1 + 0.9) = 9.26 points.", [2]],
      [rowsOf(letter).nth(4), "Passport number: one is found, which counts 0.85. The severity is critical, which weighs 10. 10 × log₂(1 + 0.85) = 8.88 points.", [4]],
    ] as [Locator, string, number[]][]) {
      await at.hover();
      assert.deepEqual([await read(letter), await lit(letter), await litRows(rowsOf(letter))], [want, its, its]);
    }
    await row(letter, 6).hover();
    assert.equal(await read(letter), "The score is 27.61, which is critical. A score is medium from 3, high from 6 and critical from 9.");
    await page.mouse.move(1, 1);
    assert.deepEqual([await read(letter), await lit(letter), await litRows(rowsOf(letter))], [IDLE, [0, 1, 2, 3, 4, 5], []]);
    // In the masked letter a piece says what it became.
    await run(masked);
    await piece(masked, 2).hover();
    assert.equal(await read(masked), "“4111 1111 1111 1111” is a card number. Its check digit is right. It becomes “**** **** **** 1111”.");
    await rowsOf(masked).nth(1).hover();
    assert.deepEqual([await read(masked), await lit(masked)], ["“fogg@example.com” is an e-mail address. The server knows it by its format alone. It becomes “****@*******.***”.", [1]]);
    // Its last frame has no points left, so a kind and the score are read with what became of them.
    await row(masked, 2).hover();
    assert.equal(await read(masked), "Card number: one is found, which counts 0.9. The severity is critical, which weighs 10. 10 × log₂(1 + 0.9) = 9.26 points. The new text has none.");
    await row(masked, 6).hover();
    assert.equal(await read(masked), "The text scores 27.61, which is critical. The new text scores 0.");
    // A placeholder has another length than what it stands for, so the places in the new text are not those in the letter.
    await mask(masked).selectOption("placeholders");
    await run(masked);
    for (const [n, want] of [
      [4, "“123456789” is a passport number. The server knows it by the label “passport number”. It becomes “[PASSPORT-NUMBER-1]”."],
      [5, "“7 Savile Row” is a street address. The server knows it by its format alone. It becomes “[STREET-ADDRESS-1]”."],
    ] as [number, string][]) {
      await rowsOf(masked).nth(n).hover();
      assert.deepEqual([await read(masked), await lit(masked)], [want, [n]]);
    }
  });
});

test("the picture is one Tab stop whose keys walk the pieces, and the table is another", async () => {
  await onLesson(DESK, async (page, { letter, masked }) => {
    for (const block of [letter, masked]) {
      await run(block);
      await page.mouse.move(1, 1);
      assert.equal(await tabStops(picture(block)), 1);
      await picture(block).focus();
      for (const [key, want] of [["ArrowRight", 0], ["ArrowRight", 1], ["End", 5], ["ArrowRight", 5], ["ArrowLeft", 4], ["Home", 0], ["ArrowLeft", 0]] as [string, number][]) {
        await page.keyboard.press(key);
        assert.deepEqual([await lit(block), (await read(block)).startsWith(`“${PIECES[want]}” is `)], [[want], true], key);
      }
      await page.keyboard.press("Escape");
      assert.deepEqual([await read(block), await lit(block)], [IDLE, [0, 1, 2, 3, 4, 5]]);
      await page.keyboard.press("ArrowRight");
      await page.keyboard.press("Tab");
      assert.equal(await read(block), IDLE, "a piece that the keys walked to is let go when the focus leaves");
      await walkTable(page, tableBox(block), rowsOf(block), reading(block), "findings");
      await oneTableStop(page, tableBox(block), "findings");
      // The page scrolls the letter from under the pointer, and a row of the picture under it.
      await pictureLeft(page, picture(block).locator(".pi-letter"), tableBox(block), rowsOf(block), reading(block), "findings");
    }
  });
});

test("a piece that a finger tapped is still read after Back, and the keys go on from it", async () => {
  await onLesson({ ...PHONE, touch: true }, async (page, { letter }) => {
    await run(letter);
    await piece(letter, 3).tap();
    const reads = await read(letter);
    assert.equal(reads, "“GB82 WEST 1234 5698 7654 32” is an IBAN. Its check digits are right.");
    await clockButton(letter, "back").tap();
    assert.deepEqual([await read(letter), await lit(letter)], [reads, [3]]);
    await piece(letter, 3).tap();
    await page.keyboard.press("ArrowRight");
    assert.deepEqual(await lit(letter), [4]);
  });
});

/** The score that a block's table ends with. */
const scoreOf = async (block: Locator): Promise<string[]> => (await htmlTable(tableBox(block))).at(-1) ?? [];
const kindsOf = async (block: Locator): Promise<string[]> => (await htmlTable(tableBox(block))).slice(0, -1).map((r) => r[1]);

test("what the lesson tells the reader to change has the effect that it says", async () => {
  await onLesson(DESK, async (_page, { letter, masked }) => {
    LESSON.says("Take out *passport*, run it again, and the number isn't reported any more.");
    await answerTo(letter, LETTER.replace(" passport", ""));
    assert.deepEqual(await kindsOf(letter), ["phone", "email", "card", "iban", "street-address"]);
    LESSON.says("Take out the sentence with the card and the IBAN and the one with the passport, then run it again. Three pieces are left, and a score of 4.84.");
    const short = LETTER.replace(/ You can charge [^.]+\./, "").replace(/ My passport [^.]+\./, "");
    assert.deepEqual([PIECES[2], PIECES[3], PIECES[4]].filter((p) => short.includes(p)), []);
    await answerTo(letter, short);
    assert.deepEqual([await kindsOf(letter), await scoreOf(letter)], [["phone", "email", "street-address"], ["score", "medium", "4.84"]]);
    LESSON.says("With a second card in the letter the count would be 1.8. That makes 14.85 points for both cards, less than twice 9.26.");
    const more = `${LETTER} My other card is 5555 5555 5555 4444.`;
    await answerTo(letter, more);
    assert.deepEqual((await htmlTable(tableBox(letter)))[2], ["4111 1111 1111 1111, 5555 5555 5555 4444", "card", "check digit", "critical, 10", "1.8", "14.85"]);
    await mask(masked).selectOption("placeholders");
    await answerTo(masked, more);
    assert.equal(await letterOf(masked), `${withPieces(NAMED)} My other card is [CARD-2].`);
    LESSON.says("If the same number comes up twice, both places get `[CARD-1]`");
    await answerTo(masked, `${LETTER} Again: 4111-1111-1111-1111.`);
    assert.equal(await letterOf(masked), `${withPieces(NAMED)} Again: [CARD-1].`);
    assert.equal((await narrations(masked))[1], "Each piece of PII becomes a placeholder: its kind and a number. [CARD-1] stands in two places, because the same card number was in both.");
    LESSON.says("They find the number in the German *Meine Reisepassnummer ist 123456789*,");
    await answerTo(letter, "Meine Reisepassnummer ist 123456789");
    assert.deepEqual([await kindsOf(letter), await scoreOf(letter)], [["passport-number"], ["score", "high", "8.88"]]);
    LESSON.says("Write *My US passport number is* in the letter, and it reports a US passport number.");
    await answerTo(letter, LETTER.replace("My passport", "My US passport"));
    assert.deepEqual([(await kindsOf(letter))[4], await scoreOf(letter)], ["us-passport", ["score", "critical", "27.61"]]);
    LESSON.says("but nothing in the Hungarian *Az útlevelem száma 123456789*.");
    await answerTo(letter, "Az útlevelem száma 123456789");
    assert.deepEqual([await narrations(letter), await letter.locator(".turbo-answer table").count()], [["The text has 28 characters. The server reads it with a set of rules, and no model is needed.", "The rules find nothing in it, so the score is 0."], 0]);
    await answerTo(masked, "Az útlevelem száma 123456789");
    assert.deepEqual(await narrations(masked), ["The server finds nothing in the text, so it changes nothing."]);
  });
});

test("one edit can cover several findings and one letter can take several stars", async () => {
  await onLesson(DESK, async (page, { masked }) => {
    await mask(masked).selectOption("placeholders");
    await answerTo(masked, "http://foo:bar@example.com/123");
    assert.equal(await letterOf(masked), "http://[URL-CREDENTIAL-1]/123");
    assert.match((await narrations(masked))[1], /share one placeholder/);
    await page.mouse.move(1, 1);
    await picture(masked).focus();
    for (let i = 0; i < 2; i++) {
      await picture(masked).press("ArrowRight");
      assert.match(await read(masked), /password in a web address.*e-mail address overlap.*together with “\[URL-CREDENTIAL-1\]”/);
    }
    await mask(masked).selectOption("stars");
    await answerTo(masked, "Lindenstraße 5");
    assert.equal(await letterOf(masked), "************* *");
    assert.match((await narrations(masked))[1], /Each masked byte gets a star/);
  });
});

test("an IMEI counts 1, the card and the IBAN count 0.9 with or without a word in front of them, and a country's own number has a name in words", async () => {
  await onLesson(DESK, async (_page, { letter }) => {
    const row = async (text: string): Promise<string[]> => {
      await answerTo(letter, text);
      return (await htmlTable(tableBox(letter)))[0];
    };
    LESSON.says("For some kinds, such as the IMEI, a label and a right check digit together count 1.");
    assert.deepEqual(await row("My IMEI is 490154203237518."), ["490154203237518", "imei", "label and check digit", "medium, 2", "1", "2.00"]);
    LESSON.says("The card and the IBAN count 0.9 with or without a word in front of them.");
    for (const text of ["4111 1111 1111 1111", "card 4111 1111 1111 1111"]) assert.deepEqual(await row(text), ["4111 1111 1111 1111", "card", "check digit", "critical, 10", "0.9", "9.26"], text);
    assert.deepEqual((await row("My DNI is 12345678Z.")).slice(0, 3), ["12345678Z", "es-dni", "check letter"]);
    assert.equal(await letter.locator(".pi-by").innerText(), "check letter");
    for (const text of ["GB82 WEST 1234 5698 7654 32", "IBAN GB82 WEST 1234 5698 7654 32"]) assert.deepEqual(await row(text), ["GB82 WEST 1234 5698 7654 32", "iban", "check digits", "high, 5", "0.9", "4.63"], text);
    // Here only the word makes a card of the number.
    assert.deepEqual(await row("The card is 490154203237518."), ["490154203237518", "card", "check digit", "critical, 10", "0.9", "9.26"]);
    // An example number that is nobody's (analysis/pii/tests/persons.rs).
    await answerTo(letter, "Mitt personnummer är 811228-9874.");
    assert.deepEqual((await narrations(letter)).slice(1), [
      "The rules find one piece of PII: a Swedish personal identity number.",
      "The Swedish personal identity number has a check digit, and it is right.",
      "The Swedish personal identity number adds 10.00 points. The score is 10.00, and 9 or more is critical.",
    ]);
  });
});

test("a text too long to draw, or with too much PII in it, is refused in words", async () => {
  await onLesson(DESK, async (page, { letter }) => {
    const requests = asked(page);
    await answerTo(letter, "a".repeat(901));
    const long = (await status(letter).textContent()) ?? "";
    assert.ok(long.includes("the text has 901 characters, and this block draws at most 900"), long);
    assert.equal(requests().length, 0, "and it is not sent");
    await answerTo(letter, Array.from({ length: 25 }, (_, i) => `a${i}@example.com`).join(" "));
    const many = (await status(letter).textContent()) ?? "";
    assert.ok(many.includes("the server finds 25 pieces of PII, and this block draws at most 24"), many);
  });
});

test("a server that sends no masked text back is named by its option, and finding and scoring still work there", async () => {
  const stack = await Stack.start({ env: { TURBO_KSERVE_PII_OUTPUT_ALLOW: "none" } });
  const browser = await chromium.launch();
  try {
    const page: Page = await open(browser, DESK, []);
    const find = await openLesson(page, stack.url, PATH, 4);
    await run(find("pii"));
    assert.deepEqual(await scoreOf(find("pii")), ["score", "critical", "27.61"]);
    assert.equal(await mask(find("pii")).count(), 0);
    const blocked = find("pii", 1);
    assert.equal(await blocked.getAttribute("data-turbo-live"), "off");
    assert.ok(await blocked.locator("button.turbo-run").isDisabled());
    assert.match(await blocked.locator(".turbo-off").innerText(), /--pii-output-allow rewritten-text/);
  } finally {
    await browser.close();
    await stack.close();
  }
});

test("on a phone the letter, its rows and a long piece without spaces stay inside the picture", async () => {
  await onLesson(PHONE, async (_page, { letter, masked }) => {
    const outside = (block: Locator): Promise<string[]> =>
      picture(block).evaluate((p) => {
        const box = p.getBoundingClientRect();
        return [...p.querySelectorAll(".pi-word, .pi-cell, .pi-row > *")].filter((e) => {
          const b = e.getBoundingClientRect();
          return b.width > 0 && (b.left < box.left - 1 || b.right > box.right + 1);
        }).map((e) => `${e.getAttribute("class")} ${e.textContent}`);
      });
    for (const block of [letter, masked]) {
      await run(block);
      assert.deepEqual(await outside(block), []);
      await boxes(block).fill(`Write to a.very.long.address.of.somebody.we.made.up@mail.department.example.com or pay to ${PIECES[3].replaceAll(" ", "")}.`);
      await run(block);
      assert.deepEqual(await outside(block), []);
    }
  });
});
