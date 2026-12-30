// The lesson "Normalization in depth" held to its numbers and to what it
// says the steps do, section by section, on the page a reader has open.
// Every change the lesson asks the reader to make is made here, in the
// block's own boxes, and what comes back is read off the page (or off
// the blocks' Rust programs). Each sentence is also found in the
// lesson's own text, so neither can change alone. The normalization
// steps need no model, so the runner's small stack answers as a reader's
// server does, and nothing here is skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { boxes, htmlTable, lessonText, open, openLesson, options, resets, run, shownCommand, typedCommand, type Find } from "./lesson-page.js";
import { Stack } from "./stack.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const PATH = "/learn/text/normalization";
const LESSON = lessonText(PATH);
const says = LESSON.says;

/** What a line of the lesson stands for once its `\u{AD}` escapes are read. */
const read = (line: string): string => line.replace(/\\u\{([0-9A-F]+)\}/gi, (_, hex) => String.fromCodePoint(parseInt(hex, 16)));
const TEXT = (LESSON.runs[0].lines.get("text") ?? []).map(read).join("\n");
const QUERIES = LESSON.runs[0].lines.get("query") ?? [];
const STEPS = LESSON.runs[0].lines.get("step") ?? [];
const [INVISIBLE, NFKC, SPACES, FOLD] = STEPS;
const NFC = "turbo:normalize:nfc";
const PRINTED = LESSON.fences("Optional: run it from a terminal", "text");
const enc = new TextEncoder();
const bytes = (s: string): number => enc.encode(s).length;
/** The bytes `range`, such as 43..59, of `text`. */
const slice = (text: string, range: string): string => {
  const [from, to] = range.split("..").map(Number);
  return new TextDecoder().decode(enc.encode(text).subarray(from, to));
};

interface Blocks {
  telegram: Locator;
  pairs: Locator;
}

/** A browser, a page and the lesson on it at `base`; the page records no error by the end of `body`. */
async function onLesson(body: (page: Page, blocks: Blocks) => Promise<void>, base = BASE): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900, reducedMotion: "reduce" }, errors);
    const find: Find = await openLesson(page, base, PATH, 2);
    await body(page, { telegram: find("normalize"), pairs: find("pairs") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const views = (block: Locator): Locator => block.locator(".nz-rail > button.nz-stop");

/** What a run of the first block says about each view, the text as sent first. */
interface Ran {
  /** The text of each view, whole, as a screen reader gets it. */
  texts: string[];
  /** The queries each view has. */
  found: string[][];
  /** Each query's bytes in the last view and in the text sent, by query; two empty cells when the last view does not have it. */
  bytes: Map<string, [string, string]>;
  /** The rows of the edits table: step, place before, was, place after, became. */
  edits: string[][];
}

/** Runs the first block with the given boxes, and reads the answer. A box that is not given stays as it is. */
async function ran(telegram: Locator, to: { text?: string; queries?: string[]; steps?: string[] } = {}): Promise<Ran> {
  if (to.text !== undefined) await boxes(telegram).nth(0).fill(to.text);
  if (to.queries) await boxes(telegram).nth(1).fill(to.queries.join("\n"));
  if (to.steps) await boxes(telegram).nth(2).fill(to.steps.join("\n"));
  await run(telegram);
  const texts: string[] = [];
  for (let k = 0; k < (await views(telegram).count()); k++) {
    await views(telegram).nth(k).click();
    texts.push((await telegram.locator(".nz-spoken").textContent()) ?? "");
  }
  const rows = (await htmlTable(telegram.locator('[aria-label="The queries, one per row"] table'))).slice(0, -2);
  const edits = telegram.locator('[aria-label="The edits, one per row"] table');
  return {
    texts,
    found: texts.map((_, view) => rows.filter((r) => r[view + 1] !== "").map((r) => r[0])),
    bytes: new Map(rows.map((r) => [r[0], [r[texts.length], r[texts.length + 1]]])),
    edits: (await edits.count()) ? await htmlTable(edits) : [],
  };
}

/** Runs the second block with the given boxes, and gives each pair's two words after the last step and since when they are equal. */
async function paired(pairs: Locator, to: { pairs?: string[]; steps?: string[] } = {}): Promise<{ words: string[][]; since: string[] }> {
  if (to.pairs) await boxes(pairs).nth(0).fill(to.pairs.join("\n"));
  if (to.steps) await boxes(pairs).nth(1).fill(to.steps.join("\n"));
  await run(pairs);
  const words = await pairs.locator(".np-pair").evaluateAll((all) => all.map((r) => [...r.querySelectorAll(".np-face:not(.out)")].map((f) => f.textContent ?? "")));
  const rows = (await htmlTable(pairs.locator('[aria-label="The pairs, one per row"] table'))).slice(0, -1);
  return { words, since: rows.map((r) => r[r.length - 1]) };
}

// ---------------------------------------------------------------------
// The opening, and why the search finds nothing

test("the telegram's last word looks like détective, and no query is in the text that was sent", async () => {
  says("Its last word is `détective`, although the box spells out the accent as `\\u{301}`. Search the telegram for `détective` and you get nothing. Click **Run** to see why, and what fixes it.");
  assert.ok(TEXT.normalize("NFC").endsWith("Fix, d\u00e9tective."), "to a reader the last word is détective");
  assert.ok(!TEXT.includes("d\u00e9tective"), "and its characters are others");
  await onLesson(async (_page, { telegram }) => {
    assert.ok((await boxes(telegram).nth(0).inputValue()).endsWith("Fix, de\\u{301}tective."), "the box has the accent by its number");
    const all = await ran(telegram);
    assert.equal(all.texts[0], TEXT);
    assert.deepEqual(all.found[0], [], "no query is found in the text as sent");
    says("Take `détective`. In your query the `é` is two bytes long. In the telegram it is three, one for the `e` and two for the accent. The bytes differ, so there is no match, and the other five searches fail the same way.");
    assert.deepEqual(["\u00e9", "e", "\u0301"].map(bytes), [2, 1, 2]);
    const [from, to] = (all.edits.find((r) => r[4].startsWith("\u00e9"))?.[1] ?? "0..0").split("..").map(Number);
    assert.equal(to - from, 3, "the é of the telegram, before the step");
    assert.equal(QUERIES.length - 1, 5);
  });
});

test("each query's row says what the telegram has in its place, by the characters' numbers", async () => {
  // A row's query is what its first cell has in code; one has its translation after it.
  const table = LESSON.table("Why the search finds nothing", 0).map(([cell, has]) => [cell.split("`")[1], has]);
  assert.deepEqual(table.map((r) => r[0]), QUERIES);
  await onLesson(async (_page, { telegram }) => {
    const all = await ran(telegram);
    const inText = (query: string): string => slice(TEXT, all.bytes.get(query)?.[1] ?? "0..0");
    assert.deepEqual(QUERIES.map(inText), ["adminis\u00adtration", "de\u0301tective", "\ufb01le", "Phileas\u00a0Fogg", "mandat \u200b\nd'arrestation", "Londres"]);
    // Every character number a row gives is in the text at that query's place, and the row names every character that is not in the query.
    for (const [query, has] of table) {
      const written = inText(query);
      const named = [...has.matchAll(/U\+([0-9A-F]{4})/g)].map((m) => String.fromCodePoint(parseInt(m[1], 16)));
      for (const c of named) assert.ok(written.includes(c) && !query.includes(c), `${query}: ${has}`);
      const strange = [...written].filter((c) => !query.includes(c) && c !== "\n" && c !== "L");
      assert.deepEqual(strange, named, `${query}: the row names what is strange in it`);
    }
    says("a soft hyphen (U+00AD) after `adminis`. It draws nothing unless the word is split there at the end of a line.");
    says("an `e` and then a combining accent (U+0301): two characters for one letter");
    says("`\ufb01` (U+FB01), one character for two letters");
    says("a space, a zero width space (U+200B) and a line break");
  });
});

// ---------------------------------------------------------------------
// Four steps fix it

test("each step makes the edits its row describes, and each view is the one before it with those edits", async () => {
  await onLesson(async (_page, { telegram }) => {
    const all = await ran(telegram);
    says("Each step reads the text the step before it made, and makes a new one.");
    assert.equal(all.texts.length, STEPS.length + 1);
    const by = (step: string): string[][] => all.edits.filter((r) => r[0] === step.split(":").pop());
    // Each view by this test's own reading of the edits: what stands between two edits is copied, and an edit's bytes are the new ones.
    STEPS.forEach((step, k) => {
      const [before, after] = [all.texts[k], all.texts[k + 1]];
      let [from, to, made] = [0, 0, ""];
      for (const [, was, , became] of by(step)) {
        const [a, b] = was.split("..").map(Number);
        const [c, d] = became.split("..").map(Number);
        made += slice(before, `${from}..${a}`) + slice(after, `${c}..${d}`);
        assert.equal(slice(before, `${from}..${a}`), slice(after, `${to}..${c}`), `${step}: what stands before ${was} is the same`);
        [from, to] = [b, d];
      }
      assert.equal(made + slice(before, `${from}..${bytes(before)}`), after, `${step}: the view is the edits put in`);
    });
    const written = (step: string, view: number): [string, string][] => by(step).map((r) => [slice(all.texts[view], r[1]), slice(all.texts[view + 1], r[3])]);
    assert.deepEqual(written(INVISIBLE, 0), [["\u00ad", ""], ["\u200b", ""]]);
    says("The bytes add up: a soft hyphen takes two and a zero width space three, so the first step leaves 5 fewer.");
    assert.deepEqual([bytes("\u00ad"), bytes("\u200b"), bytes(all.texts[0]) - bytes(all.texts[1])], [2, 3, 5]);
    says("writes a letter and its accent as one character, `\ufb01` as `fi`, and the no-break space as a space");
    assert.deepEqual(written(NFKC, 1), [["a\u0300", "\u00e0"], ["\ufb01", "fi"], ["\u00a0", " "], ["a\u0300", "\u00e0"], ["e\u0301", "\u00e9"]]);
    says("turns the telegram's capital letters into lower case");
    says("The last one changes 12 letters and no length, since `S` is one byte and so is `s`.");
    assert.equal(by(FOLD).length, 12);
    assert.equal(bytes(all.texts[3]), bytes(all.texts[4]));
    for (const [was, became] of written(FOLD, 3)) assert.deepEqual([/^[A-Z]$/.test(was), became], [true, was.toLowerCase()], was);
    // The whitespace step on its own, on a text with every case its row names. A box leaves blank lines out, so an escape makes this one.
    says("turns a run of spaces, or a line break, into one space, and a blank line into one line break. It deletes the spaces at the two ends.");
    const spaces = await ran(telegram, { text: "\\u{20}Phileas   Fogg\nand Fix\\u{A}\nPassepartout\\u{20}", queries: ["Fogg and"], steps: [SPACES] });
    assert.deepEqual(spaces.texts, [" Phileas   Fogg\nand Fix\n\nPassepartout ", "Phileas Fogg and Fix\nPassepartout"]);
    assert.deepEqual(spaces.found, [[], ["Fogg and"]]);
  });
});

test("the first step deletes 26 characters that draw nothing, and keeps the two joiners", async () => {
  says("deletes the soft hyphen, the zero width space and 24 other characters that draw nothing. It keeps the joiners that Persian, Hindi and many emoji need (U+200C and U+200D).");
  const run = (from: number, to: number): number[] => Array.from({ length: to - from + 1 }, (_, i) => from + i);
  const gone = [0xad, 0x61c, 0x200b, 0x200e, 0x200f, ...run(0x202a, 0x202e), ...run(0x2060, 0x2064), ...run(0x2066, 0x206f), 0xfeff];
  assert.equal(gone.length, 26);
  await onLesson(async (_page, { telegram }) => {
    const written = (points: number[]): string => `Fo${points.map((p) => `\\u{${p.toString(16)}}`).join("")}gg`;
    const deleted = await ran(telegram, { text: written(gone), queries: ["Fogg"], steps: [INVISIBLE] });
    assert.equal([...deleted.texts[0]].length, 30);
    assert.equal(deleted.texts[1], "Fogg", "every one of the 26 is deleted");
    const kept = await ran(telegram, { text: written([0x200c, 0x200d]) });
    assert.equal(kept.texts[1], "Fo\u200c\u200dgg", "and the joiners stay");
  });
});

test("the forms of the Unicode standard do what the lesson says their letters stand for", async () => {
  says("The C stands for composition: an `e` and its accent are joined into one `é`. The K stands for compatibility, which is what turns `\ufb01` into `fi`.");
  await onLesson(async (_page, { telegram }) => {
    const both = "e\\u{301} \\u{FB01}";
    const nfc = await ran(telegram, { text: both, queries: ["fi"], steps: [NFC] });
    assert.equal(nfc.texts[1], "\u00e9 \ufb01", "NFC composes and leaves the ligature");
    const nfkc = await ran(telegram, { steps: [NFKC] });
    assert.equal(nfkc.texts[1], "\u00e9 fi");
  });
});

test("after each step more of the six queries are found, as the caption says", async () => {
  says("A telegram goes through four normalization steps, and each step lets a search find more of the six queries in it.");
  await onLesson(async (_page, { telegram }) => {
    const all = await ran(telegram);
    const counts = all.found.map((f) => f.length);
    for (let k = 1; k < counts.length; k++) assert.ok(counts[k] > counts[k - 1], `${counts}`);
    assert.equal(counts[counts.length - 1], 6);
    for (const [query, [last, back]] of all.bytes) assert.ok(last && back, query);
  });
});

// ---------------------------------------------------------------------
// Normalize the query too

test("with the queries left as typed, Phileas Fogg is found after nfkc and lost after case-fold, and 5 of the 6 are left", async () => {
  await onLesson(async (_page, { telegram }) => {
    const both = await ran(telegram);
    says("After the last step the telegram says `phileas fogg`, in lower case. Your query is `Phileas Fogg`, and it is still found.");
    assert.equal(slice(both.texts[4], both.bytes.get("Phileas Fogg")?.[0] ?? "0..0"), "phileas fogg");
    says("Now set **Queries** to **Leave them as typed** and click **Run**. `Phileas Fogg` is found after `nfkc` and lost again after `case-fold`, so the last view has 5 of the 6. Set **Queries** back to **Normalize them too** before you go on.");
    await telegram.locator("select").selectOption({ label: "Leave them as typed" });
    const typed = await ran(telegram);
    assert.deepEqual(typed.found.map((f) => f.includes("Phileas Fogg")), [false, false, true, true, false]);
    assert.deepEqual(typed.found.map((f) => f.length), [0, 1, 4, 5, 5]);
    assert.deepEqual(typed.texts, both.texts, "the text is normalized as before");
    assert.match(await note(telegram), /5 of the 6 queries are found in the last view\.$/);
    await telegram.locator("select").selectOption({ label: "Normalize them too" });
    assert.equal((await ran(telegram)).found[4].length, 6);
  });
});

// ---------------------------------------------------------------------
// Show the text you sent

test("the lesson's table has the bytes and the lengths the page gives, and the text sent has the characters the steps took away", async () => {
  await onLesson(async (_page, { telegram }) => {
    const all = await ran(telegram);
    const table = LESSON.table("Show the text you sent", 0);
    assert.equal(table.length, 3);
    for (const [cell, view, sent] of table) {
      const [last, back] = all.bytes.get(cell.replaceAll("`", "")) ?? ["", ""];
      assert.equal(view, `${last}, ${bytes(slice(all.texts[4], last))} bytes`, cell);
      assert.equal(sent, `${back}, ${bytes(slice(TEXT, back))} bytes`, cell);
    }
    says("`43..59` means from byte 43 up to byte 59, not counting byte 59.");
    assert.equal(slice(TEXT, "43..59"), "adminis\u00adtration");
    says("The soft hyphen, the combining accent and the line break are all back.");
    const missing = table.map(([cell]) => {
      const [last, back] = all.bytes.get(cell.replaceAll("`", "")) ?? ["", ""];
      const view = slice(all.texts[4], last);
      return [...slice(TEXT, back)].filter((c) => !view.includes(c)).join("");
    });
    assert.deepEqual(missing, ["\u00ad", "e\u0301".slice(1), "\u200b\n"]);
  });
});

// ---------------------------------------------------------------------
// The order matters

test("with the whitespace step at the top mandat d'arrestation is never found, because two spaces stay, and The lesson's own puts the steps back", async () => {
  await onLesson(async (_page, { telegram }) => {
    says("In the box with the steps, move `turbo:normalize:whitespace` to the top and click **Run**. Now `mandat d'arrestation` is never found.");
    const all = await ran(telegram, { steps: [SPACES, INVISIBLE, NFKC, FOLD] });
    for (const [view, f] of all.found.entries()) assert.ok(!f.includes("mandat d'arrestation"), `view ${view}`);
    assert.deepEqual(all.bytes.get("mandat d'arrestation"), ["", ""]);
    says("When the whitespace step ran, the zero width space still stood between the space and the line break, so the step left a space on each side of it.");
    assert.ok(all.texts[0].includes("mandat \u200b\nd'arrestation"));
    assert.ok(all.texts[1].includes("mandat \u200b d'arrestation"));
    says("Then `invisible` deleted the character in the middle, and two spaces stayed where your query has one.");
    for (const text of all.texts.slice(2)) assert.ok(text.includes("mandat  d'arrestation"), text);
    assert.equal(all.found[4].length, 5, "the other five are found");
    says("So delete the invisible characters first and tidy up the spaces later. Click **The lesson's own** above the box to put the steps back.");
    const own = resets(telegram).nth(2);
    assert.equal(await own.textContent(), "The lesson's own");
    await own.click();
    assert.equal(await boxes(telegram).nth(2).inputValue(), STEPS.join("\n"));
    assert.equal((await ran(telegram)).found[4].length, 6);
  });
});

test("turbo:normalize does the three in one step and keeps the line breaks, and the whitespace step after it finds the phrase over the end of a line but runs the paragraphs together", async () => {
  await onLesson(async (_page, { telegram }) => {
    says("`turbo:normalize`, with nothing after it, deletes the invisible characters, then does what `nfkc` does, then tidies up the spaces. It keeps your line breaks, though, so here it would miss `mandat d'arrestation`.");
    const parts = await ran(telegram, { steps: [INVISIBLE, NFKC] });
    const one = await ran(telegram, { steps: ["turbo:normalize"] });
    assert.equal(one.texts.length, 2, "one step makes one view");
    // Its view is the view of the two steps with the spaces at a line's end taken away: the text has no other spaces to tidy up.
    assert.equal(one.texts[1], parts.texts[2].replace(/ +\n/g, "\n"));
    assert.equal(one.texts[1].split("\n").length, TEXT.split("\n").length, "as many lines as were sent");
    assert.ok(!one.found[1].includes("mandat d'arrestation"), "the phrase runs on over the end of a line");
    says("Adding `turbo:normalize:whitespace` after it finds the phrase, but it costs you the paragraphs: `turbo:normalize` has already made one line break of every blank line, and the second step makes a space of that.");
    const both = await ran(telegram, { steps: ["turbo:normalize", SPACES] });
    assert.ok(both.found[2].includes("mandat d'arrestation"));
    const folded = await ran(telegram, { steps: ["turbo:normalize", SPACES, FOLD] });
    assert.equal(folded.found[3].length, 6);
    assert.equal(folded.texts[3], "suez \u00e0 londres. rowan, directeur police, administration centrale, scotland place. je file voleur de banque, phileas fogg. envoyez sans retard mandat d'arrestation \u00e0 bombay (inde anglaise). fix, d\u00e9tective.");
    // Paste a real blank line between paragraphs. The text box preserves it.
    const paragraphs = { text: "First paragraph,\nwrapped.\n\nSecond paragraph.", queries: ["paragraph, wrapped"] };
    const joined = await ran(telegram, { ...paragraphs, steps: ["turbo:normalize", SPACES] });
    assert.deepEqual(joined.texts.slice(1), ["First paragraph,\nwrapped.\nSecond paragraph.", "First paragraph, wrapped. Second paragraph."]);
    says("For a text with wrapped lines and paragraphs, name the three steps yourself.");
    const named = await ran(telegram, { ...paragraphs, steps: [INVISIBLE, NFKC, SPACES] });
    assert.equal(named.texts[3], "First paragraph, wrapped.\nSecond paragraph.");
  });
});

// ---------------------------------------------------------------------
// How much is too much?

test("five pairs become equal and three never do, each at the step the lesson names", async () => {
  await onLesson(async (_page, { pairs }) => {
    says("Eight pairs of words go through three normalization steps: five pairs become equal, and three never do.");
    const { words, since } = await paired(pairs);
    assert.deepEqual(since, ["nfc", "nfkc", "nfkc", "case-fold", "case-fold", "never", "never", "never"]);
    says("so the two spellings of `Vi\u1ec7t Nam` become equal, and nobody can see a difference on the screen.");
    says("The fullwidth digits in `\uff18\uff10\u65e5\u9593`, Japanese for \"80 days\", are a form of `80`, so a search for either spelling finds both.");
    says("But `\u00b2` counts as a form of `2`, so `10\u00b2` becomes `102`, and those are different numbers.");
    assert.deepEqual(words[2], ["102", "102"]);
    says("The German `\u00df` becomes `ss`, so `Stra\u00dfe` and `STRASSE` are equal.");
    assert.deepEqual(words[3], ["strasse", "strasse"]);
    says("The Greek `\u03c2`, an `s` that only stands at the end of a word, becomes the ordinary `\u03c3`, and so `\u03c6\u03c9\u03c2` (\"light\") is found in capitals, as `\u03a6\u03a9\u03a3`, too.");
    assert.deepEqual(words[4], ["\u03c6\u03c9\u03c3", "\u03c6\u03c9\u03c3"]);
    says("Case folding has one rule for all languages, and it turns that `\u0130` into an `i` followed by a combining dot (U+0307). You can hardly see the dot, but the word is 10 bytes long with it, and `istanbul` has 8.");
    // In Turkish the two are the same word: JavaScript has the rule for that language.
    assert.equal("\u0130STANBUL".toLocaleLowerCase("tr"), "istanbul");
    assert.equal("istanbul".toLocaleUpperCase("tr"), "\u0130STANBUL");
    assert.deepEqual(words[5], ["i\u0307stanbul", "istanbul"]);
    assert.deepEqual(words[5].map(bytes), [10, 8]);
    says("`r\u00e9sum\u00e9` and `resume` stay different too, and so do the curly and the straight apostrophe in `l\u2019Inde`: none of these steps removes an accent or straightens a quote.");
    assert.deepEqual(words[6], ["r\u00e9sum\u00e9", "resume"]);
    assert.deepEqual(words[7], ["l\u2019inde", "l'inde"]);
  });
});

test("nfkc alone does what nfc does and replaces the compatibility characters as well, which nfc leaves alone", async () => {
  await onLesson(async (_page, { pairs }) => {
    says("**`turbo:normalize:nfkc`** does the same, and it also replaces **compatibility characters**, which Unicode treats as other forms of characters it already has.");
    const lines = [...(LESSON.runs[1].lines.get("pair") ?? []).slice(0, 3), "\ufb01le | file"];
    const kept = await paired(pairs, { pairs: lines, steps: [NFC] });
    assert.deepEqual(kept.since, ["nfc", "never", "never", "never"]);
    assert.deepEqual(kept.words.slice(1).map((w) => w[0]), ["\uff18\uff10\u65e5\u9593", "10\u00b2", "\ufb01le"], "nfc leaves them alone");
    const replaced = await paired(pairs, { steps: [NFKC] });
    assert.deepEqual(replaced.since, ["nfkc", "nfkc", "nfkc", "nfkc"]);
  });
});

// ---------------------------------------------------------------------
// Which steps should you use? and Where to go next

test("with nfc in the place of nfkc 10² stays apart from 102, and the four steps of the lesson do not keep them apart", async () => {
  await onLesson(async (_page, { telegram }) => {
    says("| do that in a text where `10\u00b2` must not become `102` | the same, with `turbo:normalize:nfc` in place of `turbo:normalize:nfkc` |");
    const [text, queries] = ["Une pie\u0300ce de 10\u00b2 m", ["10\u00b2", "102", "PI\u00c8CE"]];
    const apart = await ran(telegram, { text, queries, steps: [INVISIBLE, NFC, SPACES, FOLD] });
    assert.deepEqual(apart.found[4], ["10\u00b2", "PI\u00c8CE"]);
    const mixed = await ran(telegram, { steps: STEPS });
    assert.deepEqual(mixed.found[4], ["10\u00b2", "102", "PI\u00c8CE"], "a search for 102 finds the 10²");
  });
});

test("without nfkc only détective is lost, because the other steps do the rest, and nfc in its place finds all six", async () => {
  await onLesson(async (_page, { telegram }) => {
    says("In the first block, delete `turbo:normalize:nfkc` and click **Run**. You lose only `d\u00e9tective`.");
    const without = await ran(telegram, { steps: [INVISIBLE, SPACES, FOLD] });
    assert.deepEqual(QUERIES.filter((q) => !without.found[3].includes(q)), ["d\u00e9tective"]);
    says("The whitespace step makes a space of the no-break space too, and `case-fold` writes `\ufb01` as `fi`.");
    assert.ok(!without.found[1].includes("Phileas Fogg") && without.found[2].includes("Phileas Fogg"), "the whitespace step finds it");
    assert.ok(!without.found[2].includes("file") && without.found[3].includes("file"), "case-fold finds it");
    says("Then write `turbo:normalize:nfc` in its place, and all six are found again.");
    const nfc = await ran(telegram, { steps: [INVISIBLE, NFC, SPACES, FOLD] });
    assert.deepEqual(nfc.found[4], QUERIES);
  });
});

// ---------------------------------------------------------------------
// Optional: run it from a terminal

test("the lesson's two commands and the two the blocks show, typed into a shell, print what the lesson prints, and that is what the page shows", async () => {
  says("The [normalize program](../examples/normalize.rs) sends the telegram and each query through one function, so they can't end up with different steps:");
  says("It prints how many queries each view has, and then where each one is:");
  says("The [pairs program](../examples/pairs.rs) makes the second block's call:");
  const commands = LESSON.fences("Optional: run it from a terminal", "sh").map((c) => c.replace(/\\\n\s*/g, "").trim());
  assert.equal(commands.length, 2);
  assert.equal(PRINTED.length, 2);
  const stack = await Stack.start();
  try {
    await onLesson(async (_page, { telegram, pairs }) => {
      for (const [block, example, k] of [
        [telegram, "normalize", 0],
        [pairs, "pairs", 1],
      ] as [Locator, string, number][]) {
        const shown = await shownCommand(block);
        assert.equal(await typedCommand(commands[k], example, stack.grpc, BIN), PRINTED[k], `the lesson's ${example} command prints what the lesson shows`);
        assert.equal(await typedCommand(shown, example, stack.grpc, BIN), PRINTED[k], `the command the ${example} block shows prints the same`);
      }
      assert.deepEqual(options(await shownCommand(telegram)).filter(([key]) => key === "step").map(([, v]) => v), STEPS);
      const all = await ran(telegram);
      const [first, table, places] = PRINTED[0].split("\n\n").map((part) => part.trimEnd().split("\n"));
      assert.deepEqual(first, [`${bytes(TEXT)} bytes sent, ${STEPS.length} views made with ${all.edits.length} edits`]);
      assert.deepEqual(
        table.slice(1).map((l) => l.trim().split(/\s{2,}/)),
        all.texts.map((text, k) => {
          const name = k ? (STEPS[k - 1].split(":").pop() ?? "") : "as sent";
          const edits = all.edits.filter((r) => r[0] === name).length;
          return [String(bytes(text)), ...(k ? [String(edits)] : []), `${all.found[k].length} of ${QUERIES.length}`, name];
        }),
        "the program's first table is the page's",
      );
      assert.deepEqual(places.slice(1).map((l) => l.trim().split(/\s{2,}/)), [...all.bytes].map(([query, [last, back]]) => [last, back, query]), "and so is its second");
      const { since } = await paired(pairs);
      const rows = PRINTED[1].split("\n\n")[1].trimEnd().split("\n").slice(1);
      assert.deepEqual(rows.map((l) => l.trim().split(/\s{2,}/)[1]), since);
      assert.equal(await note(pairs), `The server answered: ${PRINTED[1].split("\n")[0]}.`);
    }, stack.url);
  } finally {
    await stack.close();
  }
});

test("single and repeated spaces and line breaks read differently in the list and table", async () => {
  await onLesson(async (_page, { telegram }) => {
    const result = await ran(telegram, { text: "a  b\na b", queries: ["a b", "a  b", "a\\u{A}b"], steps: [NFC] });
    const labels = ["a b", "a\\u{20}\\u{20}b", "a\\u{A}b"];
    assert.deepEqual(await telegram.locator(".nz-q .nz-word").allInnerTexts(), labels);
    assert.deepEqual([...result.bytes.keys()], labels);
    assert.deepEqual([...result.bytes.values()], [["5..8", "5..8"], ["0..4", "0..4"], ["", ""]]);
  });
});

test("a joiner inside a grapheme is visible in the query label", async () => {
  await onLesson(async (_page, { telegram }) => {
    const queries = ["ab", "a\\u{200D}b", "a\\u{200C}b", "a\\u{2060}b", "a\\u{202E}b"];
    const result = await ran(telegram, { text: "ab", queries, steps: [INVISIBLE] });
    assert.deepEqual(await telegram.locator(".nz-q .nz-word").allInnerTexts(), queries);
    assert.deepEqual([...result.bytes.keys()], queries);
    assert.deepEqual(result.found[1], [queries[0], queries[3], queries[4]]);
  });
});

test("one compatibility edit can cover more than the letter that matched", async () => {
  await onLesson(async (_page, { telegram }) => {
    const result = await ran(telegram, { text: "ＡＢ", queries: ["a", "b"] });
    assert.deepEqual([...result.bytes.values()], [["0..1", "0..6"], ["1..2", "0..6"]]);
  });
});

test("both s matches after the owl point back to the same source letter", async () => {
  await onLesson(async (_page, { telegram }) => {
    says("The table shows the first match and `+1` for the other.");
    const result = await ran(telegram, { text: "🦉ß", queries: ["s"] });
    assert.equal(result.texts.at(-1), "🦉ss");
    assert.deepEqual(result.bytes.get("s"), ["4..5 +1", "4..6 +1"]);
  });
});

test("U+FEFF stays in the source view and the edit that deletes it", async () => {
  await onLesson(async (_page, { telegram }) => {
    const result = await ran(telegram, { text: "\\u{FEFF}🚢 Fogg", queries: ["Fogg"], steps: [INVISIBLE] });
    assert.deepEqual(result.texts, ["\ufeff🚢 Fogg", "🚢 Fogg"]);
    assert.deepEqual(result.bytes.get("Fogg"), ["5..9", "8..12"]);
    assert.match(result.edits[0][2], /U\+FEFF/);
  });
});

test("a joiner cannot hide the space or backslash before it in either query list", async () => {
  await onLesson(async (_page, { telegram }) => {
    const queries = ["a \\u{200D}b", "a\\u{20}\\u{20}\\u{200D}b", "a\\u{A0}\\u{200D}b", "\\u{20}\\u{200D}b", "\\u{5C}\\u{200D}"];
    const result = await ran(telegram, { text: "ab", queries, steps: [NFC] });
    assert.deepEqual(await telegram.locator(".nz-q .nz-word").allInnerTexts(), queries);
    assert.deepEqual([...result.bytes.keys()], queries);
  });
});
