// The lesson "Stemming, lemmas and stopwords" in a real browser against
// the runner's own server (scripts/e2e-web.sh). Its first four blocks
// need no model, so here they run. These tests hold how the page opens,
// what a run sends, each table against the words the server gives without
// the page, what the lesson says its four texts show, and what it tells
// the reader to try. How the picture moves is in
// learn-stems-picture.test.ts. The runner serves no model with a lemma
// head, so here the last block is off with the reason; it runs in
// learn-lemmas.test.ts and learn-lemmas-numbers.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import type { Locator, Page } from "playwright";
import { AnalyzeQueryRequestSchema } from "../src/gen/turbo_analyze_query_pb.js";
import { boxes, calls, firstScreen, htmlTable, lineBoxes, message, narration, narrations, options, outsideBlocks, press, run, sent, shownCommand, status, widths, type Opened } from "./lesson-page.js";
import { direct, LESSON, MODEL, onLesson, QUERY, type Blocks, type Stemmed } from "./stems-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const DESK = { width: 1280, height: 900, reducedMotion: "reduce" } as const;
const lesson = (o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> => onLesson(BASE, o, body);

/** The text, the search and the language of the lesson's block `i`. */
const setOf = (i: number): { text: string; query: string; language: string } => {
  const { lines } = LESSON.runs[i];
  return { text: (lines.get("text") ?? []).join("\n"), query: (lines.get("query") ?? [])[0], language: (lines.get("language") ?? [])[0] };
};
const language = (block: Locator): Locator => block.locator("label.turbo-pick", { hasText: "Language" }).locator("select");

/** The table for `words`, made here from the server's own answer: a row for each stem with its words and their count, the stems with the most words first, then the stopwords. */
function tableFor(words: readonly Stemmed[]): string[][] {
  const named = (some: readonly Stemmed[]): [string, number][] => {
    const small = [...new Set(some.map((w) => w.written.toLowerCase()))];
    return small.map((s) => {
      const same = some.filter((w) => w.written.toLowerCase() === s).map((w) => w.written);
      return [same.includes(s) ? s : same[0], same.length];
    });
  };
  const text = (all: [string, number][]): string => all.map(([w, n]) => (n > 1 ? `${w} ×${n}` : w)).join(", ");
  const kept = words.filter((w) => !w.stop);
  const stems = [...new Set(kept.map((w) => w.stem))].map((stem) => ({ stem, its: kept.filter((w) => w.stem === stem) }));
  const stops = words.filter((w) => w.stop);
  return [
    ...stems.sort((a, b) => b.its.length - a.its.length).map(({ stem, its }) => [stem, text(named(its)), String(its.length)]),
    ...(stops.length ? [["stopwords", text(named(stops).sort((a, b) => b[1] - a[1])), String(stops.length)]] : []),
  ];
}

test("four blocks stem a text in three languages, the fifth has a model, and the lesson's commands pass the same settings", () => {
  assert.deepEqual(LESSON.runs.map((r) => r.name), ["stems", "stems", "stems", "stems", "lemmas"]);
  assert.deepEqual([0, 1, 2, 3].map((i) => [setOf(i).query, setOf(i).language]), [["travels", "en"], ["voyages", "fr"], ["juna", "fi"], ["to be or not to be", "en"]]);
  const [stems, lemmas] = LESSON.fences("Optional: run it from a terminal", "sh").map((command) => options(command.replaceAll("\\\n", " ").split(" -- ")[1]));
  const { text, query, language } = setOf(0);
  assert.deepEqual(stems, [["text", text], ["query", query], ["language", language]]);
  assert.deepEqual(lemmas, [["text", LESSON.runs[4].lines.get("text")?.[0]]]);
});

for (const [name, width, height] of [
  ["desktop", 1280, 800],
  ["phone", 390, 844],
] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the lesson opens with its five run blocks, no error and no sideways scroll (${name}, ${colorScheme})`, async () => {
      await lesson({ width, height, colorScheme }, async (page, blocks) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Stemming, lemmas and stopwords");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 5);
        for (const block of [blocks.english, blocks.french, blocks.finnish, blocks.hamlet]) await run(block);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
        assert.deepEqual(await outsideBlocks(page), []);
      });
    });
  }
}

for (const [width, height] of [[1280, 800], [390, 844]]) {
  test(`the first Run button is on the first screen at ${width} by ${height}`, async () => {
    await lesson({ width, height }, async (page, { english }) => {
      const at = await firstScreen(page, english);
      assert.equal(at.scrollY, 0);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
    });
  });
}

test("a run sends the text and the search, both in the block's language", async () => {
  await lesson(DESK, async (page, { english }) => {
    const { text } = setOf(0);
    assert.equal(await english.getAttribute("data-turbo-live"), "on", "this block needs no model");
    const asked = calls(page, QUERY);
    const last = (): string[][] =>
      asked.bodies.slice(-2).map((b) => fromBinary(AnalyzeQueryRequestSchema, message(b, false))).map((r) => [r.query, ...r.fieldProfiles.map((f) => f.language)]).sort((a, b) => b[0].length - a[0].length);
    await run(english);
    assert.equal(asked.count(), 2);
    assert.deepEqual(last(), [[text, "en", "en"], ["travels", "en", "en"]]);
    await lineBoxes(english).fill("  the papers ");
    await language(english).selectOption("de");
    await run(english);
    assert.equal(asked.count(), 4);
    assert.deepEqual(last(), [[text, "de", "de"], ["the papers", "de", "de"]]);
    assert.equal(await english.locator(".turbo-answer .st-figure").count(), 1, "the second answer replaces the first");
    const command = await shownCommand(english);
    assert.ok(command.startsWith("cargo run -p turbo-manual-examples --example stems -- "), command);
    assert.deepEqual(new Map(options(command)).get("language"), "de");
  });
});

test("the four tables have the stems and stopwords that the server gives without the page", async () => {
  await lesson(DESK, async (_page, blocks) => {
    for (const [i, block] of [blocks.english, blocks.french, blocks.finnish, blocks.hamlet].entries()) {
      const { text, language: code } = setOf(i);
      await run(block);
      assert.deepEqual(await htmlTable(block.locator(".st-table")), tableFor(await direct(BASE).words(text, code)), `block ${i + 1}`);
    }
  });
});

test("before stemming, the search counts folded words in any order, including stopwords", async () => {
  await lesson(DESK, async (_page, { english, french }) => {
    await boxes(french).fill("café");
    await lineBoxes(french).fill("cafe");
    await run(french);
    assert.match((await narrations(french))[0], /before stemming finds 1 of them/);
    await boxes(english).fill("red train the train");
    await lineBoxes(english).fill("train the red");
    await run(english);
    assert.match((await narrations(english))[0], /before stemming finds 4 of them/);
  });
});

test("each story ends with what the lesson says the search finds", async () => {
  await lesson(DESK, async (_page, blocks) => {
    const story = async (block: Locator): Promise<string[]> => (await run(block), narrations(block));
    assert.deepEqual(await story(blocks.english), [
      "The text has 38 words. A search for “travels” before stemming finds none of them.",
      "17 words are stopwords, such as “the”, “in” and “that”. They are in nearly every text, so finding one says little.",
      "The other 21 words go on in lower case.",
      "The English stemmer cuts endings off. It changes 11 of the 21: “traveller”, for one, becomes “travel”.",
      "Words with the same stem go on the same card: 21 words, 16 cards.",
      "The search takes the same steps and becomes “travel”. Now it finds 3 words: travel, traveller and travelled.",
    ]);
    LESSON.says("In the first text, 17 of the 38 words turned pale. *The*, *he*, *in* and *of* are **stopwords**");
    const french = await story(blocks.french);
    assert.equal(french[2], "The other 16 words go on in lower case and without accents: “voyagé” becomes “voyage”.");
    assert.equal(french.at(-1), "The search takes the same steps and becomes “voyag”. Now it finds 3 words: voyagé, voyageait and voyage.");
    LESSON.says("*Voyagé*, *voyageait* and *voyage* are filed under `voyag`. *Voyageurs*, the travellers, are not: the French rules stop at `voyageur`.");
    assert.ok((await htmlTable(blocks.french.locator(".st-table"))).some(([stem, words]) => stem === "voyageur" && words === "voyageurs"));
    const finnish = await story(blocks.finnish);
    assert.equal(finnish[0], "The text has 15 words. A search for “juna” before stemming finds 1 of them.");
    assert.equal(finnish.at(-1), "The search takes the same steps and stays “juna”. Now it finds 9 words: juna, junan, junaa, junassa, junasta, junaan, junalla, junalta and junat.");
    LESSON.says("Compared as whole words, *juna* matches 1 of the 15. By its stem it matches 9. The other six are plurals");
    assert.deepEqual((await htmlTable(blocks.finnish.locator(".st-table"))).map((r) => [r[0], r[2]]), [["juna", "9"], ["jun", "6"]]);
    const hamlet = await story(blocks.hamlet);
    assert.equal(hamlet.at(-1), "All 6 words of the search are stopwords. With stopwords left out, there is nothing to look for, and the search finds nothing.");
    assert.deepEqual((await htmlTable(blocks.hamlet.locator(".st-table"))).map((r) => [r[0], r[2]]), [["question", "1"], ["stopwords", "9"]]);
    LESSON.says("one of the best-known lines in English is one word long: *question*");
  });
});

test("the French text with English rules: the search finds two words, and none is a stopword", async () => {
  LESSON.says("Now set **Language** to **English** and click **Run**.");
  LESSON.says("so *voyageait* keeps its ending, and the search finds two words instead of three. None of the French words is on the English list of stopwords either, so *il* and *ne* get cards as well.");
  await lesson(DESK, async (_page, { french }) => {
    assert.equal(await language(french).inputValue(), "fr");
    await language(french).selectOption({ label: "English" });
    await run(french);
    const story = await narrations(french);
    assert.equal(story[1], "None of the words is on the list of English stopwords.");
    assert.equal(story.at(-1), "The search takes the same steps and becomes “voyag”. Now it finds 2 words: voyagé and voyage.");
    const stems = (await htmlTable(french.locator(".st-table"))).map((r) => r[0]);
    assert.ok(stems.includes("il") && stems.includes("ne") && !stems.includes("stopwords"), stems.join(" "));
  });
});

test("a search for import finds what is important in the text about tea that the lesson has the reader try", async () => {
  LESSON.says("Put `Tea is an import, and tea is important.` in the text box and search for *import*.");
  await lesson(DESK, async (_page, { english }) => {
    await boxes(english).fill("Tea is an import, and tea is important.");
    await lineBoxes(english).fill("import");
    await run(english);
    assert.equal(await narration(english).textContent(), "The search takes the same steps and stays “import”. Now it finds 2 words: import and important.");
  });
});

test("the story says what each language does to capitals and accents before its rules", async () => {
  await lesson(DESK, async (_page, { english }) => {
    // Finnish keeps its dots, German spells its umlauts out, and Spanish drops its accents.
    for (const [code, text, says] of [
      ["fi", "Äiti lähti työstä", "All 3 words go on in lower case."],
      ["de", "Züge fahren", "Both words go on in lower case, and “züge” becomes “zuege”."],
      ["es", "Camión pequeño", "Both words go on in lower case and without accents: “camión” becomes “camion”."],
    ]) {
      await boxes(english).fill(text);
      await lineBoxes(english).fill("tren");
      await language(english).selectOption(code);
      await run(english);
      assert.equal((await narrations(english))[2], says, code);
    }
  });
});

test("the Language box offers ten languages", async () => {
  LESSON.says("The **Language** box offers the ten that also have a list of stopwords.");
  await lesson(DESK, async (_page, { english }) => {
    const names = await language(english).locator("option").allTextContents();
    assert.deepEqual(names, ["English", "Danish", "Dutch", "Finnish", "French", "German", "Italian", "Portuguese", "Russian", "Spanish"]);
  });
});

test("a search for nothing and a text that is too long are refused in words, and nothing is sent", async () => {
  await lesson(DESK, async (page, { english }) => {
    const asked = sent(page);
    await lineBoxes(english).fill("   ");
    assert.equal(await english.locator("button.turbo-run").isDisabled(), true);
    assert.equal(await status(english).textContent(), "Write at least one line to run.");
    await lineBoxes(english).fill("travels");
    await boxes(english).fill("word ".repeat(121));
    await press(english);
    assert.equal(await status(english).textContent(), "This block could not make its call, and nothing was sent: the text has 605 characters, and this block draws at most 600");
    assert.deepEqual(asked, []);
    await boxes(english).fill("word ".repeat(120));
    await run(english);
    assert.equal(await narration(english).textContent(), "The search takes the same steps and becomes “travel”. No card has that stem, so it finds nothing.");
    await lineBoxes(english).fill("?!");
    await run(english);
    assert.equal(await narration(english).textContent(), "The search has no word in it, so it finds nothing.");
  });
});

test("without a model that gives lemmas the last block is off with the reason, and shows its picture and the lesson's own words", async () => {
  LESSON.says("Until it is loaded, the block below stays off.");
  await lesson(DESK, async (_page, { english, lemmas }) => {
    assert.equal(await lemmas.getAttribute("data-turbo-live"), "off");
    assert.equal(await lemmas.locator("button.turbo-run").isDisabled(), true);
    const why = ((await lemmas.locator(".turbo-off").textContent()) ?? "").trim();
    assert.ok(why.startsWith("Off: ") && why.includes("turbo-tagger:lemmas"), why);
    const fallback = lemmas.locator(".turbo-fallback");
    assert.equal(await fallback.isVisible(), true);
    assert.ok(((await fallback.textContent()) ?? "").includes(LESSON.captions[4]));
    LESSON.says(`The one here is \`${MODEL}\`, and it reads English.`);
    // The blocks that need no model run without it.
    await run(english);
  });
});
