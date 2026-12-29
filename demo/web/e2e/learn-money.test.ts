// The lesson "The currency behind a dollar sign" in a real browser: what
// each run sends, what the page says of the article and of the three
// short texts, frame by frame and number by number, and that each change
// that the lesson tells the reader to make has the effect that it says.
// The numbers in the lesson's own words are held to the server in
// examples/manual/tests/money.rs and money/rates.rs. How the picture moves
// is in learn-money-picture.test.ts, and money-page.ts has what both share.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Locator } from "playwright";
import { asked, boxes, calls, counter, failedWith, firstScreen, frameCount, htmlTable, narrations, open, openLesson, options, outsideBlocks, press, run, seek, shownCommand, status, typedCommand, widths } from "./lesson-page.js";
import { BASE, board, coins, CONVERTED, DESK, DOCUMENT, LESSON, notes, onLesson, PATH, rowsOf, runWith, shown, SIGN, tableBox, targets, textOf, type Shown } from "./money-page.js";
import { Stack } from "./stack.js";

const BIN = process.env.TURBO_E2E_BIN ?? "";
const says = LESSON.says;
const [CAFE, TWO, AGENCY] = [3, 4, 5].map(textOf);
/** The report's amounts, in its order. */
const AMOUNTS = ["A$50,000", "$50,000", "$50,000", "$100,000", "$100,000", "$60,000", "$1", "$100,000", "$5"];
const nine = <T>(first: T, other: T): T[] => AMOUNTS.map((_, i) => (i ? other : first));
/** The report's table with these in the column of the target currency. */
const converted = (values: readonly string[]): string[][] => AMOUNTS.map((a, i) => [a, "AUD", values[i], i ? "the document" : "the amount", i ? "0.8" : "1"]);
const IN_DOLLARS = ["49,534.13", "49,534.13", "49,534.13", "99,068.26", "99,068.26", "59,440.95", "0.99", "99,068.26", "4.95"];
const IN_WON = ["55,087,396", "55,087,396", "55,087,396", "110,174,792", "110,174,792", "66,104,875", "1,102", "110,174,792", "5,509"];
const table = (block: Locator): Promise<string[][]> => htmlTable(tableBox(block));
const SIX = ["United States $", "Australia $", "Canada $", "New Zealand $", "Singapore $", "Hong Kong $"];

test("the lesson has six blocks, and its command has the last one's text and a home country", () => {
  assert.deepEqual(LESSON.runs.map((r) => [r.name, r.lines.get("step")?.[0], r.lines.get("sample")?.[0]]), [["money", SIGN, "flood_levy.txt"], ["money", DOCUMENT, "flood_levy.txt"], ["money", CONVERTED, "flood_levy.txt"], ...[0, 1, 2].map(() => ["money", CONVERTED, undefined])]);
  const [command] = LESSON.fences("Optional: run it from a terminal", "sh").map((c) => options(c.replaceAll("\\\n", " ").split(" -- ")[1]));
  assert.deepEqual(command, [["text", AGENCY], ["step", CONVERTED], ["target-currency", "USD"], ["home-country", "US"], ["publication-date", "2026-12-24"]]);
});

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`every block of the lesson runs, with no error and no sideways scroll (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, blocks) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "The currency behind a dollar sign");
        for (const block of Object.values(blocks) as Locator[]) await run(block);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
        assert.deepEqual(await outsideBlocks(page), []);
      });
    });
  }
}

test("with no script each block shows its picture, loaded, over the lesson's caption", async () => {
  const images = ["sign", "evidence", "converted", "cafe", "two", "agency"].map((n) => `figures/money-${n}.webp`);
  assert.deepEqual(LESSON.runs.map((r) => r.lines.get("image")?.[0]), images);
  const browser = await chromium.launch();
  try {
    const page = await (await browser.newContext({ javaScriptEnabled: false, viewport: { width: 1280, height: 900 } })).newPage();
    await page.goto(`${BASE}${PATH}`);
    const blocks = page.locator("figure.turbo-block");
    assert.equal(await blocks.count(), images.length);
    for (const [k, image] of images.entries()) {
      const img = blocks.nth(k).locator(".turbo-fallback img");
      await page.waitForFunction((e) => (e as HTMLImageElement).complete, await img.elementHandle());
      assert.deepEqual([await img.getAttribute("src"), await img.getAttribute("alt"), await img.isVisible()], [`/learn/${image}`, LESSON.captions[k], true]);
      assert.equal(await img.evaluate((e) => (e as HTMLImageElement).naturalWidth), 1340, "twice as wide as the picture on a desktop");
      assert.equal(((await blocks.nth(k).locator(":scope > figcaption").textContent()) ?? "").trim(), LESSON.captions[k]);
    }
  } finally {
    await browser.close();
  }
});

for (const [width, height] of [[1280, 800], [390, 844]]) test(`the first Run button fits at ${width} by ${height}`, async () => {
  await onLesson({ width, height }, async (page, { signs }) => {
    const at = await firstScreen(page, signs);
    assert.equal(at.scrollY, 0);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
  });
});

test("every run sends the text, and another currency is a new run on it, never one on what was converted before", async () => {
  await onLesson(DESK, async (page, { signs, evidence, converted, cafe }) => {
    const requests = asked(page);
    /** What the requests since the last look ask for. */
    let seen = 0;
    const next = (): [string, string[], number][] => {
      const all = requests().slice(seen);
      seen += all.length;
      return all.map((r) => [r.text.slice(0, 26), r.steps, r.initialGraph.length]);
    };
    const report = "Thursday, January 27, 2011";
    await run(signs);
    assert.deepEqual(next(), [[report, [SIGN], 0]]);
    await run(evidence);
    assert.deepEqual(next(), [[report, [SIGN], 0], [report, [DOCUMENT], 0]]);
    await run(converted);
    assert.deepEqual(next(), [[report, [SIGN], 0], [report, [CONVERTED], 0]]);
    await runWith(converted, { target: "Korean won (KRW)" });
    assert.deepEqual(next(), [[report, [SIGN], 0], [report, [CONVERTED], 0]]);
    assert.equal(new Set(requests().map((r) => r.text)).size, 1, "the whole article, each time");
    const { moneyConversion, moneyCurrency } = requests().at(-1)!;
    assert.deepEqual([moneyConversion?.targetCurrency, moneyConversion?.publicationDate, moneyConversion?.roundToMinorUnit, moneyCurrency], ["KRW", "", true, undefined]);
    await runWith(cafe, { home: "Australia", date: "2026-12-24" });
    const [plain, full] = requests().slice(seen);
    assert.deepEqual([plain.steps, plain.moneyCurrency, plain.moneyConversion], [[SIGN], undefined, undefined], "the signs alone know no home country");
    assert.deepEqual([full.text, full.moneyCurrency?.homeCountry, full.moneyConversion?.publicationDate], [CAFE, "AU", "2026-12-24"]);
  });
});

test("by the sign alone, eight of the report's nine amounts are in US dollars", async () => {
  says("The server finds nine amounts of money in the report.");
  says("`A$50,000` has an A in front, so it's in Australian dollars. The other eight have a **bare** `$`");
  await onLesson(DESK, async (_page, { signs }) => {
    await run(signs);
    assert.equal(await counter(signs).textContent(), "Frame 4 of 4", "reduced motion opens on the last frame");
    assert.deepEqual(await narrations(signs), [
      "The server reads a text of 368 words.",
      "It finds nine amounts of money.",
      "It reads each amount by its sign. A$50,000 is in Australian dollars, and the eight amounts with a bare $ are in US dollars.",
      "But the server knows 28 currencies with the sign $. Australia, Canada and New Zealand write their own dollars with it, and so do many other countries.",
    ]);
    const [unread, bySign] = [nine<Shown>(["A", "", "", ""], ["", "", "", ""]), nine<Shown>(["A", "AUD", "SIGN", "known"], ["US", "USD", "SIGN", "sign"])];
    for (const [f, amounts, its] of [
      [0, unread, SIX],
      [1, unread, SIX],
      [2, bySign, ["United States $ assumed", ...SIX.slice(1)]],
      [3, bySign, SIX.map((c) => `${c} any`)],
    ] as [number, Shown[], string[]][]) {
      await seek(signs, f);
      assert.deepEqual([await shown(signs), await coins(signs)], [amounts, its], `frame ${f + 1}`);
    }
    assert.deepEqual(await table(signs), AMOUNTS.map((a, i) => [a, i ? "USD" : "AUD", "the sign"]));
    assert.deepEqual(await notes(signs), []);
  });
});

test("the rest of the report turns the eight into Australian dollars, each with its reason", async () => {
  await onLesson(DESK, async (_page, { evidence }) => {
    await run(evidence);
    assert.deepEqual(await narrations(evidence), [
      "By the sign alone, eight of the nine amounts are in US dollars. What else does the text say?",
      "The text names Australia six times in four sentences, with words such as “Queensland” and “Australians”. It names no other country.",
      "One amount says whose dollars it means: A$50,000.",
      "The names and A$50,000 agree, so the eight amounts with a bare $ are in Australian dollars too.",
    ]);
    const bySign = nine<Shown>(["A", "AUD", "WRITTEN", "known"], ["US", "USD", "SIGN", "sign"]);
    const [us, , ...rest] = SIX;
    for (const [f, amounts, its] of [
      [0, bySign, [`${us} assumed`, "Australia $", ...rest]],
      [1, bySign, [`${us} assumed`, "Australia $ 6", ...rest]],
      [2, bySign, [`${us} assumed`, "Australia A$ 6", ...rest]],
      [3, nine<Shown>(["A", "AUD", "WRITTEN", "known"], ["A", "AUD", "DOCUMENT", "known"]), [us, "Australia A$ 6 gold", ...rest]],
    ] as [number, Shown[], string[]][]) {
      await seek(evidence, f);
      assert.deepEqual([await shown(evidence), await coins(evidence)], [amounts, its], `frame ${f + 1}`);
    }
    assert.deepEqual(await table(evidence), AMOUNTS.map((a, i) => [a, "AUD", i ? "the document" : "the amount", i ? "0.8" : "1"]));
    assert.deepEqual(await notes(evidence), ["How often the text names a country: Australia 6 in 4 sentences."]);
    says("That makes six for Australia, in four sentences, and the text names no other country.");
    // The names that the picture marks are the ones that the lesson counts.
    const named = await evidence.locator(".mo-mark.mo-name").allTextContents();
    const counted = LESSON.table("What the rest of the text says", 0).map(([words, , times]) => [words.split(", ").reduce((n, w) => n + named.filter((m) => m === w).length, 0), Number(times)]);
    assert.deepEqual([counted, named.length], [[[1, 1], [3, 3], [2, 2]], 6]);
    // The words and the numbers of the board and the table are those of the lesson's own table.
    const sources = new Map(LESSON.table("What the rest of the text says", 1).map(([source, confidence]) => [source.replaceAll("`", ""), confidence]));
    assert.deepEqual([sources.get("WRITTEN"), sources.get("DOCUMENT"), sources.get("GIVEN"), sources.get("DEFAULT")], ["1", "0.8", "0.9", "0"]);
  });
});

test("the report in US dollars and in won at the rate of its day, and at the rate of another", async () => {
  await onLesson(DESK, async (_page, { converted: block }) => {
    await run(block);
    assert.deepEqual(await narrations(block), [
      "All nine amounts are in Australian dollars: A$50,000 says so, and the names in the text agree.",
      "The first full date in the text is 27 January 2011. On that day one Australian dollar was 0.9907 US dollars.",
      "At that rate A$50,000 comes to 49,534.13 US dollars.",
    ]);
    const decided = nine<Shown>(["A", "AUD", "WRITTEN", "known"], ["A", "AUD", "DOCUMENT", "known"]);
    for (const [f, amounts, its] of [
      [0, decided, ["", ""]],
      [1, decided, ["27 JAN 2011", "1 AUD = 0.9907 USD"]],
      [2, IN_DOLLARS.map((v): Shown => ["A", "AUD", v, "known"]), ["27 JAN 2011", "1 AUD = 0.9907 USD"]],
    ] as [number, Shown[], string[]][]) {
      await seek(block, f);
      assert.deepEqual([await shown(block), await board(block)], [amounts, its], `frame ${f + 1}`);
    }
    assert.deepEqual(await table(block), converted(IN_DOLLARS));
    const counts = "The answer's counts: converted 9, left out 0, without a date 0, without a rate 0.";
    assert.deepEqual(await notes(block), ["How often the text names a country: Australia 6 in 4 sentences.", "Rate of 27 January 2011: 1 AUD = 0.9906825568797400 USD.", counts]);

    says("For a reader in Seoul, choose **Korean won** in the menu and run it again. Now it is 55,087,396 won.");
    await runWith(block, { target: "Korean won (KRW)" });
    assert.deepEqual([await table(block), (await notes(block))[1]], [converted(IN_WON), "Rate of 27 January 2011: 1 AUD = 1101.747923438064 KRW."]);
    assert.equal((await narrations(block)).at(-1), "At that rate A$50,000 comes to 55,087,396 Korean won.");
    assert.deepEqual(await block.locator(".mo-table th").allTextContents().then((all) => all.slice(0, 5)), ["amount", "currency", "in KRW", "decided by", "confidence"]);

    says("Go back to US dollars, type `2026-12-24` as the date of publication and run it again. At the rate of that day the same `A$50,000` comes to 32,582.87 US dollars.");
    await runWith(block, { target: "US dollars (USD)", date: "2026-12-24" });
    assert.deepEqual((await narrations(block)).slice(1), ["The request gives the date of publication, 24 December 2026. On that day one Australian dollar was 0.6517 US dollars.", "At that rate A$50,000 comes to 32,582.87 US dollars."]);
    assert.equal((await table(block))[0][2], "32,582.87");

    says("Convert the report into euros, and check `A$50,000` by hand. The ECB's rate on that day was 1.3845 Australian dollars for one euro.");
    await runWith(block, { target: "Euros (EUR)", date: "" });
    assert.equal((await table(block))[0][2], (50_000 / 1.3845).toLocaleString("en", { maximumFractionDigits: 2 }));
    await runWith(block, { target: "Australian dollars (AUD)" });
    assert.deepEqual([await frameCount(block), (await narrations(block))[1], (await table(block))[0][2]], [2, "The first full date in the text is 27 January 2011. All nine amounts are in Australian dollars already, so they stay as they are.", "50,000.00"]);
  });
});

test("a day without a rate takes the last one before it, and eight days after the last one nothing is converted", async () => {
  says("up to seven days back. So 26 December 2026, the Saturday after Christmas Day, gets the rate of 24 December.");
  says("If there is none in those seven days either, the amount is not converted.");
  await onLesson(DESK, async (_page, { converted: block }) => {
    const last = "The last rate before it is of 24 December 2026, when one Australian dollar was 0.6517 US dollars.";
    for (const [date, day] of [["2026-12-26", "26 December 2026"], ["2026-12-31", "31 December 2026"]]) {
      await runWith(block, { date });
      assert.equal((await narrations(block))[1], `The request gives the date of publication, ${day}. ${last}`);
      assert.deepEqual([(await table(block))[0][2], (await notes(block))[1]], ["32,582.87", "Rate of 24 December 2026: 1 AUD = 0.6516573239093346 USD."]);
      assert.deepEqual(await board(block), [`${date.slice(-2)} DEC 2026`, "1 AUD = 0.6517 USD"], "the board has the date of the text");
    }
    await runWith(block, { date: "2027-01-01" });
    assert.equal((await narrations(block)).at(-1), "The request gives the date of publication, 1 January 2027. For Australian dollars and US dollars the server has no rate of that day or of the seven days before it, so it converts nothing.");
    assert.deepEqual(await table(block), converted(AMOUNTS.map(() => "not converted")));
    assert.deepEqual((await notes(block)).slice(1), ["The answer's counts: converted 0, left out 0, without a date 0, without a rate 9."]);
  });
});

test("an older day at the start of a text gives a wrong rate, until the request has the date of publication", async () => {
  const begins = "The floods of 27 January 2011 are history";
  says(`But a text that begins with *${begins}* gets the rates of 2011, even if it was written yesterday.`);
  await onLesson(DESK, async (_page, { cafe }) => {
    await runWith(cafe, { text: `${begins}. Milk now costs A$3.10.` });
    assert.deepEqual((await narrations(cafe)).slice(-2), ["The first full date in the text is 27 January 2011. On that day one Australian dollar was 0.9907 US dollars.", "At that rate A$3.10 comes to 3.07 US dollars."]);
    says("So send the date of publication whenever you know it.");
    await runWith(cafe, { date: "2026-12-24" });
    assert.deepEqual((await narrations(cafe)).slice(-2), ["The request gives the date of publication, 24 December 2026. On that day one Australian dollar was 0.6517 US dollars.", "At that rate A$3.10 comes to 2.02 US dollars."]);
  });
});

/** What the page shows of an amount that nothing decides: question marks, and never a currency. */
const OPEN: Shown = ["?", "???", "UNDECIDED", "open"];
const undecided = (amount: string): string[] => [amount, "undecided", "not converted", "nothing", "0"];

test("the price of the coffee stays undecided, then has a currency, and then an amount in US dollars", async () => {
  await onLesson(DESK, async (_page, { cafe }) => {
    const none = "The text has no date and the request gives none, so the server converts nothing. Today's rate would be wrong for an old text.";
    await run(cafe);
    assert.deepEqual(await narrations(cafe), [
      "By the sign alone, $5 is in US dollars. What else does the text say?",
      "The text names Australia once, with “Adelaide”. It names no other country.",
      "$5 stays undecided, because no dollar amount in the text says whose dollars it means.",
      "The currency of $5 is not known, so there is nothing to convert. The text has no date either, and the request gives none.",
    ]);
    assert.deepEqual([await shown(cafe), await board(cafe), await table(cafe)], [[OPEN], ["NO DATE"], [undecided("$5")]]);
    assert.deepEqual(await notes(cafe), ["How often the text names a country: Australia 1 in 1 sentence.", "The answer's reason for $5: NONE_WRITTEN.", "The answer's counts: converted 0, left out 1, without a date 0, without a rate 0."]);
    says("So `$5` stays undecided, and the server doesn't convert it. A line below the table gives the reason, `NONE_WRITTEN`.");

    says("choose **Australia** in the menu and run it again. Now `$5` is in Australian dollars.");
    says("the counts under the table say so: *without a date 1*.");
    await runWith(cafe, { home: "Australia" });
    assert.deepEqual(await narrations(cafe), ["By the sign alone, $5 is in US dollars.", "The request gives Australia as the home country.", "So $5 is in Australian dollars.", none]);
    assert.deepEqual([await shown(cafe), await table(cafe)], [[["A", "AUD", "GIVEN", "known"]], [["$5", "AUD", "not converted", "the home country", "0.9"]]]);
    assert.deepEqual(await notes(cafe), ["The answer's counts: converted 0, left out 0, without a date 1, without a rate 0."]);

    says("Type `2026-12-24` as the date of publication and run it again, and `$5` comes to 3.26 US dollars.");
    await runWith(cafe, { date: "2026-12-24" });
    assert.deepEqual([(await narrations(cafe)).at(-1), await shown(cafe)], ["At that rate $5 comes to 3.26 US dollars.", [["A", "AUD", "3.26", "known"]]]);
    // With a date alone there is still no currency, and the page does not blame the date.
    await runWith(cafe, { home: "Not given" });
    assert.deepEqual([(await narrations(cafe)).at(-1), await shown(cafe)], ["The request gives the date of publication, 24 December 2026. The currency of $5 is not known, so there is nothing to convert.", [OPEN]]);
    // A country whose money has another sign does not make a dollar of its own.
    await runWith(cafe, { home: "United Kingdom" });
    assert.deepEqual([(await narrations(cafe))[2], await shown(cafe), (await notes(cafe))[0]], ["$5 stays undecided, because the money of the United Kingdom has another sign.", [OPEN], "The answer's reason for $5: HOME_COUNTRY."]);
  });
});

test("a second country with a dollar keeps a price open, and without its name the server is wrong", async () => {
  says("two sentences name Canada, the first with *Toronto* and the second with *Canadian*.");
  await onLesson(DESK, async (_page, { two }) => {
    await run(two);
    assert.deepEqual(await narrations(two), [
      "By the sign alone, $3.20 is in US dollars. What else does the text say?",
      "The text names Canada twice in two sentences and the United States once.",
      "One amount says whose dollars it means: C$142.10.",
      "$3.20 stays undecided, because the text also names the United States, which has a dollar of its own.",
      "The request gives the date of publication, 24 December 2026. On that day one Canadian dollar was 0.6962 US dollars.",
      "At that rate C$142.10 comes to 98.93 US dollars. $3.20 is not converted, because its currency is not known.",
    ]);
    assert.deepEqual(await two.locator(".mo-mark.mo-name").allTextContents(), ["Toronto", "Canadian", "New York"]);
    assert.deepEqual([await shown(two), await table(two)], [[["C", "CAD", "98.93", "known"], OPEN], [["C$142.10", "CAD", "98.93", "the amount", "1"], undecided("$3.20")]]);
    says("So `$3.20` stays undecided, and the reason is `OTHER_COUNTRY`.");
    assert.deepEqual((await notes(two)).slice(0, 2), ["How often the text names a country: Canada 2 in 2 sentences, United States 1 in 1 sentence.", "The answer's reason for $3.20: OTHER_COUNTRY, with the country US."]);
    says("Take out `In New York, ` and run it again.");
    says("`$3.20` turns into Canadian dollars.");
    await runWith(two, { text: TWO.replace("In New York, ", "") });
    assert.ok(!(await notes(two)).join().includes("reason"), "and no amount has a reason then");
    assert.deepEqual([(await narrations(two))[3], await shown(two)], ["The names and C$142.10 agree, so $3.20 is in Canadian dollars too.", [["C", "CAD", "98.93", "known"], ["C", "CAD", "2.23", "known"]]]);
  });
});

test("an agency in the dateline keeps a price open, without it the server is wrong, and the home country puts it right", async () => {
  await onLesson(DESK, async (_page, { agency }) => {
    await run(agency);
    assert.deepEqual(await narrations(agency), [
      "By the sign alone, $118 is in US dollars. What else does the text say?",
      "The text names Australia twice in two sentences, with “PERTH” and “Australia”. It names no other country. It says that it comes from “Reuters”, an international news agency.",
      "One amount says whose dollars it means: A$14.20.",
      "$118 stays undecided, because agencies such as Reuters may use $ for US dollars even in a story about another country.",
      "The request gives the date of publication, 24 December 2026. On that day one Australian dollar was 0.6517 US dollars.",
      "At that rate A$14.20 comes to 9.25 US dollars. $118 is not converted, because its currency is not known.",
    ]);
    assert.deepEqual([await shown(agency), await table(agency)], [[["A", "AUD", "9.25", "known"], OPEN], [["A$14.20", "AUD", "9.25", "the amount", "1"], undecided("$118")]]);

    says("`$118` stays undecided, and the reason is `AGENCY`.");
    assert.equal((await notes(agency))[1], "The answer's reason for $118: AGENCY.");

    says("Now take out `(Reuters) ` and run it again.");
    says("and `$118` turns into Australian dollars. That is wrong.");
    const local = AGENCY.replace("(Reuters) ", "");
    await runWith(agency, { text: local });
    assert.deepEqual([(await narrations(agency))[3], (await shown(agency))[1]], ["The names and A$14.20 agree, so $118 is in Australian dollars too.", ["A", "AUD", "76.90", "known"]]);

    says("Choose it and run the text once more, with the agency or without. `$118` is in US dollars, and `A$14.20` still says for itself that it isn't.");
    // The lesson prints the same from a terminal.
    const [printed] = LESSON.fences("Optional: run it from a terminal", "text");
    const rows = printed.split("\n").slice(1, 3).map((line) => line.split(/ {2,}/));
    assert.deepEqual(rows, [["A$14.20", "AUD", "9.25", "WRITTEN", "1"], ["$118", "USD", "118.00", "GIVEN", "0.9"]]);
    for (const text of [local, AGENCY]) {
      await runWith(agency, { text, home: "United States" });
      assert.deepEqual((await table(agency)).map((r) => r.filter((_, i) => i !== 3)), rows.map((r) => r.filter((_, i) => i !== 3)));
      assert.deepEqual([await shown(agency), (await narrations(agency))[2]], [[["A", "AUD", "9.25", "known"], ["US", "USD", "118.00", "known"]], "So $118 is in US dollars."]);
    }
  });
});

test("an amount in the currency of the reader stays as it is, and an undecided one is not called one of them", async () => {
  await onLesson(DESK, async (_page, { cafe, two, agency }) => {
    const texas = "The Texas grocer Orex raised prices in Dallas. Milk is US$3.10. Bread is $4.50. It has 40 shops in Texas and in Ohio.";
    for (const [block, change, own, value, open, dollars] of [
      [two, { target: "Canadian dollars (CAD)" }, "C$142.10", "142.10", "$3.20", "Canadian dollars"],
      [agency, { target: "Australian dollars (AUD)" }, "A$14.20", "14.20", "$118", "Australian dollars"],
      [cafe, { text: texas, date: "2026-12-24" }, "US$3.10", "3.10", "$4.50", "US dollars"],
    ] as [Locator, Parameters<typeof runWith>[1], string, string, string, string][]) {
      await runWith(block, change);
      const last = `The request gives the date of publication, 24 December 2026. ${own} is in ${dollars} already, so it stays as it is. ${open} is not converted, because its currency is not known.`;
      assert.equal((await narrations(block)).at(-1), last);
      const [first, second] = await table(block);
      assert.deepEqual([first[2], second, (await shown(block))[1]], [value, undecided(open), OPEN]);
    }
    // The bare sign of an American text needs the home country, too.
    says("The server never carries US dollars over to a bare sign. Even a long list of American cities won't settle it.");
    await runWith(cafe, { home: "United States" });
    assert.deepEqual([(await narrations(cafe)).at(-1), (await table(cafe))[1]], ["The request gives the date of publication, 24 December 2026. US$3.10 and $4.50 are in US dollars already, so they stay as they are.", ["$4.50", "USD", "4.50", "the home country", "0.9"]]);
  });
});

test("each other reason that the server has for an undecided amount is told in words and by its name", async () => {
  await onLesson(DESK, async (_page, { cafe }) => {
    for (const [text, amount, why, name] of [
      ["It costs $500 pesos.", "$500", "the words beside the number do not make clear which currency it is", "WORDS"],
      ["The club has $5 million US players.", "$5 million", "the words beside the number do not make clear which currency it is", "WORDS"],
      ["The deal was worth C$50 million ($38 million).", "$38 million", "the text seems to give one amount in two currencies and names only one of them", "SAID_TWICE"],
      ["The deal was worth €50 million ($65 million).", "$65 million", "the text seems to give one amount in two currencies and names only one of them", "SAID_TWICE"],
      ["PERTH, Australia (CNN) -- Australians in Sydney paid A$90 for it and $5.", "$5", "the text starts with a city and its country, as papers do in stories for readers abroad", "FOREIGN_DATELINE"],
      ["Australians in Perth paid A$90, NZ$5 and $6.", "$6", "other amounts in the text point to different dollars, such as A$90 and NZ$5", "WRITTEN_DISAGREE"],
      ["Australians in Perth paid A$90, and Canadians 100 million Canadian dollars. Then it was $6.", "$6", "other amounts in the text point to different dollars", "WRITTEN_DISAGREE"],
      ["Australians in Perth paid US$90 and $6.", "$6", "the text marks its US dollars, as in US$90, so a bare $ can be another dollar", "ONLY_US_DOLLARS"],
      ["It cost $5, said Australians in Perth, and then A$6.", "$5", "the first dollar amount in the text does not say whose dollars it means", "BARE_FIRST"],
      ["A farmer in Perth paid A$90 for it and $5.", "$5", "the text names Australia only once", "PLACES"],
      ["Australians in Perth paid A$90 for it and $5.", "$5", "the text names Australia in one sentence only", "PLACES"],
      ["Australians paid A$90 for it. One in Perth paid $5. The French in France did not.", "$5", "the text names France as often as Australia", "PLACES"],
      ["The hat is £20.", "£20", "no amount with this sign says which currency it means", "NONE_WRITTEN"],
      ["The deal was worth €50 million. The bonus is $5 million.", "$5 million", "no dollar amount in the text says whose dollars it means", "NONE_WRITTEN"],
    ]) {
      await runWith(cafe, { text });
      const told = (await narrations(cafe)).filter((s) => s.includes(" undecided"));
      assert.deepEqual([told, (await notes(cafe)).filter((s) => s.includes("reason"))], [[`${amount} stays undecided, because ${why}.`], [`The answer's reason for ${amount}: ${name}.`]], text);
      const n = (await table(cafe)).findIndex((row) => row[0] === amount);
      assert.deepEqual([(await shown(cafe))[n], (await table(cafe))[n]], [OPEN, undecided(amount)]);
    }
  });
});

test("a reason and the credit of an agency say no more than the server knows", async () => {
  await onLesson(DESK, async (_page, { cafe }) => {
    for (const [text, want] of [
      // The price in brackets is another one, and the server takes it for the same.
      ["It costs A$50 ($20 for children). Lunch is $7.", "$20 and $7 stay undecided, because the text seems to give one amount in two currencies and names only one of them."],
      // The first amount can be in US dollars, and nothing says that it is.
      ["Australian miner Orex paid A$5 million. The club has $5 million US players. It cost $7.", "$5 million stays undecided, because the words beside the number do not make clear which currency it is. $7 stays undecided, because other amounts in the text point to different dollars."],
      // Only the last line shows an agency, and it names none.
      ["Australian miner Orex rose to A$14.20. Perth is its home. Iron ore rose to $118.\n(Reporting by Jane Doe; Editing by John Roe)", "The text names Australia twice in two sentences, with “Australian” and “Perth”. It names no other country. The server takes it for a story of an international news agency."],
    ]) {
      await runWith(cafe, { text });
      assert.ok((await narrations(cafe)).includes(want), `${text}: ${(await narrations(cafe)).join(" | ")}`);
    }
  });
});

test("from the frame that decides on, no undecided amount looks like US dollars", async () => {
  await onLesson(DESK, async (_page, { cafe, two, agency }) => {
    for (const block of [cafe, two, agency]) {
      await run(block);
      const all = await narrations(block);
      const from = all.findIndex((s) => s.includes(" stays undecided"));
      assert.ok(from > 0);
      for (let f = from; f < all.length; f++) {
        await seek(block, f);
        assert.deepEqual((await shown(block)).filter((s) => s[3] !== "known"), [OPEN], `frame ${f + 1}`);
        assert.ok(!(await block.locator(".mo-row[data-amount]").last().textContent())?.includes("USD"));
      }
      assert.equal(await rowsOf(block).last().getAttribute("data-source"), "undecided");
      assert.ok(!(await rowsOf(block).last().textContent())?.includes("USD"));
    }
  });
});

test("the page names the article's title, source, date and licence, and has all of its text", async () => {
  await onLesson(DESK, async (page, { signs, evidence, converted, cafe }) => {
    const [title, article, licence] = ["Australia announces levy bill to offset cost of Queensland floods", "https://en.wikinews.org/wiki/Australia_announces_levy_bill_to_offset_cost_of_Queensland_floods", "https://creativecommons.org/licenses/by/2.5/"];
    for (const block of [signs, evidence, converted]) {
      await run(block);
      assert.equal(await block.locator(".mo-credit").textContent(), `The picture shows parts of the article “${title}”, Wikinews, 27 January 2011, CC BY 2.5.`);
    }
    says(`[${title}](${article}) from Wikinews, 27 January 2011, under the [CC BY 2.5](${licence}) licence.`);
    for (const [words, href] of [[title, article], ["CC BY 2.5", licence]]) assert.equal(await page.locator("article.lesson > p a", { hasText: words }).getAttribute("href"), href);
    const whole = signs.locator("details.mo-whole");
    await whole.locator("summary").click();
    const words = (await whole.locator("p").allTextContents()).join(" ").split(/\s+/).filter(Boolean);
    assert.equal(words.length, 368);
    for (const amount of AMOUNTS) assert.ok(words.join(" ").includes(amount));
    // A text of the lesson's own has no such line.
    await run(cafe);
    assert.equal(await cafe.locator(".mo-credit, .mo-whole").count(), 0);
  });
});

test("a server without rates is named by its flag, and the steps that convert nothing work there", async () => {
  const stack = await Stack.start({ rates: false });
  const browser = await chromium.launch();
  try {
    const page = await open(browser, DESK, []);
    const find = await openLesson(page, stack.url, PATH, 6);
    await run(find("money", 1));
    assert.equal((await narrations(find("money", 1))).at(-1), "The names and A$50,000 agree, so the eight amounts with a bare $ are in Australian dollars too.");
    for (const n of [2, 3]) {
      await press(find("money", n));
      assert.equal(await failedWith(find("money", n)).textContent(), "FAILED_PRECONDITION: this server has no exchange rates. Start it with --exchange-rates and a file of rates, as this lesson shows, and run this again");
    }
  } finally {
    await browser.close();
    await stack.close();
  }
});

test("the command under each block prints what the page shows", async () => {
  const stack = await Stack.start();
  try {
    await onLesson(DESK, async (_page, blocks) => {
      const by = new Map([["WRITTEN", "the amount"], ["DOCUMENT", "the document"], ["GIVEN", "the home country"], ["DEFAULT", "nothing"]]);
      await targets(blocks.converted).selectOption("KRW");
      for (const block of Object.values(blocks) as Locator[]) {
        await run(block);
        const printed = await typedCommand(await shownCommand(block), "money", stack.grpc, BIN);
        const [, ...rows] = printed.split("\n\n")[0].trimEnd().split("\n").map((line) => line.split(/ {2,}/));
        // By the sign alone, the program has no column for what decided.
        const shows = (await table(block)).map((r) => r.map((cell) => cell.replaceAll(",", "")).filter((cell) => cell !== "the sign"));
        assert.deepEqual(rows.map((r) => r.map((cell) => by.get(cell) ?? cell.replaceAll(",", ""))), shows);
      }
    }, stack.url);
  } finally {
    await stack.close();
  }
});

test("a text too long to send, a date that is none and a text without money are answered in words", async () => {
  await onLesson(DESK, async (page, { cafe }) => {
    const { count } = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
    await boxes(cafe).fill("a".repeat(6001));
    await press(cafe);
    const long = (await status(cafe).textContent()) ?? "";
    assert.ok(long.includes("the text has 6001 characters, and this block takes at most 6000"), long);
    assert.equal(count(), 0, "and it is not sent");
    await runWith(cafe, { text: "There is no money here." });
    assert.deepEqual([await narrations(cafe), await rowsOf(cafe).count()], [["The server reads a text of 5 words.", "It finds no amount of money."], 0]);
    await boxes(cafe).fill(CAFE);
    await cafe.locator(".turbo-lines input.turbo-line").fill("24 December");
    await press(cafe);
    assert.match((await failedWith(cafe).textContent()) ?? "", /^INVALID_ARGUMENT: .*publication_date must be a date such as 2011-01-27$/);
  });
});

test("the reader can choose a destination and restrict conversion without rewriting the source", async () => {
  const browser = await chromium.launch();
  const errors: string[] = [];
  try {
    const page = await browser.newPage({ locale: "fr-CA", viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
    page.on("pageerror", (e) => errors.push(e.message));
    const find = await openLesson(page, BASE, PATH, 6);
    const report = find("money", 2);
    const agency = find("money", 5);
    const rule = (block: Locator) => block.getByLabel("Evidence for conversion");
    assert.equal(await report.getByLabel("Convert to (browser suggests CAD)").inputValue(), "USD");
    assert.equal(await agency.getByLabel("Home country").inputValue(), "none");
    await rule(report).selectOption("written");
    await run(report);
    const rows = await table(report);
    assert.deepEqual(rows[0], converted(IN_DOLLARS)[0]);
    for (const row of rows.slice(1)) assert.deepEqual(row.slice(1), ["AUD", "not converted", "the document", "0.8"]);
    assert.match((await notes(report)).join(" "), /converted 1, left out 8, without a date 0, without a rate 0/);
    assert.match((await narrations(report)).join(" "), /below the chosen level/);
    const cafe = find("money", 3);
    await rule(cafe).selectOption("written");
    await runWith(cafe, { home: "Australia", date: "2026-12-24" });
    assert.equal((await shown(cafe))[0][2], "GIVEN", "the board still reads decided by");
    assert.match((await notes(cafe)).join(" "), /converted 0, left out 1, without a date 0, without a rate 0/);
    await rule(agency).selectOption("written");
    await runWith(agency, { home: "United States" });
    assert.deepEqual((await table(agency))[1], ["$118", "USD", "not converted", "the home country", "0.9"]);
    assert.equal((await shown(agency))[1][2], "LEFT OUT");
    await runWith(agency, { home: "Australia", target: "Pounds sterling (GBP)" });
    assert.deepEqual((await shown(agency))[1].slice(1, 3), ["AUD", "LEFT OUT"]);
    assert.match((await notes(agency)).join(" "), /converted 1, left out 1, without a date 0, without a rate 0/);
    await rule(agency).selectOption("given");
    await runWith(agency, { home: "United States", target: "Korean won (KRW)" });
    assert.deepEqual((await table(agency)).map((r) => r[1]), ["AUD", "USD"]);
    assert.ok((await table(agency)).every((r) => r[2] !== "not converted"));
    const cmd = await shownCommand(agency);
    assert.match(cmd, /--convert-from 'given'/);
    assert.match(cmd, /--home-country 'US'/);
    const again = await openLesson(page, BASE, PATH, 6);
    assert.equal(await again("money", 5).getByLabel("Convert to (previous choice KRW)").inputValue(), "USD");
    assert.equal(await again("money", 5).getByLabel("Home country").inputValue(), "none");
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
});
