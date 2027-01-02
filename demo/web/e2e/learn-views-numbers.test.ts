// The lesson "Views and offsets" held to its numbers. Both blocks call
// AnalyzeDocumentProgressive with named steps and no model, so the
// runner's small stack gives the numbers a reader's server gives, and
// nothing here is skipped. Every number the lesson states about what the
// reader sees is read off the page, off the blocks' Rust programs, or off
// a call of the test's own, and each is also found in the lesson's text,
// so neither can change alone: when a number in the lesson stops being
// what the page shows, the test that holds it fails and says which.

import assert from "node:assert/strict";
import { test } from "node:test";
import { createClient, ConnectError } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalysisService, type AnalyzeProgressiveEvent } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import { annotationsOf, finalOf, spanOf, typedOf } from "../src/learn/analysis.js";
import { boxes, htmlTable, lessonText, narration, narrations, open, openLesson, options, pointed, run, seek, shownCommand, typedCommand, type Find } from "./lesson-page.js";
import { Stack } from "./stack.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const PATH = "/learn/start/views-and-offsets";
const LESSON = lessonText(PATH);
const says = LESSON.says;

/** A line of a block's box as the text it stands for: `\u{AD}` is the one character U+00AD, as the lesson says. */
const unescape = (line: string): string => line.replace(/\\u\{([0-9a-fA-F]{1,6})\}/g, (_, hex: string) => String.fromCodePoint(Number.parseInt(hex, 16)));
const enc = new TextEncoder();
const dec = new TextDecoder();
const bytes = (s: string): number => enc.encode(s).length;
/** The bytes `start..end` of a text's UTF-8, as text. */
const cut = (text: string, s: { start: number; end: number }): string => dec.decode(enc.encode(text).subarray(s.start, s.end));
/** `5..7` as a span. */
const spanIn = (s: string): { start: number; end: number } => {
  const m = /^(\d+)\.\.(\d+)$/.exec(s);
  if (!m) throw new Error(`not a span: ${s}`);
  return { start: Number(m[1]), end: Number(m[2]) };
};
const width = (s: string): number => spanIn(s).end - spanIn(s).start;

const VIEW_TEXT = (LESSON.runs[0].lines.get("text") ?? []).map(unescape).join("\n");
const OFFSET_TEXT = (LESSON.runs[1].lines.get("text") ?? []).map(unescape).join("\n");
const WORDS = "turbo-tokenize:uax29-untyped";
const CLEAN = "turbo:normalize";
const FOLD = "turbo:normalize:case-fold";

interface Blocks {
  views: Locator;
  offsets: Locator;
}

/** A browser, a page and the lesson on it at `base`; the page records no error by the end of `body`. */
async function onLesson(body: (page: Page, blocks: Blocks) => Promise<void>, base = BASE): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900, reducedMotion: "reduce" }, errors);
    const find: Find = await openLesson(page, base, PATH, 2);
    await body(page, { views: find("views"), offsets: find("offsets") });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const menu = (block: Locator): Locator => block.locator("label.turbo-pick select");
const changeTable = (views: Locator): Locator => views.locator('.vt-tables table[aria-labelledby$="-changes"]');
const wordTable = (views: Locator): Locator => views.locator('.vt-tables table[aria-labelledby$="-words"]');
const offsetTable = (offsets: Locator): Locator => offsets.locator("table.turbo-offsets-table");

/** One row of the table of changes: its number, its two spans, what each side holds (from the code points the cells print), its kind and what happened. */
interface ChangeRow {
  n: string;
  sentSpan: string;
  viewSpan: string;
  sent: string;
  view: string;
  kind: string;
  happened: string;
}

/** The rows of the views block's table of changes. */
function changes(views: Locator): Promise<ChangeRow[]> {
  return changeTable(views)
    .locator("tbody tr")
    .evaluateAll((trs) =>
      trs.map((tr) => {
        const cells = [...tr.children] as HTMLElement[];
        const chars = (c: HTMLElement): string => [...c.querySelectorAll(".cp")].map((p) => String.fromCodePoint(Number.parseInt((p.textContent ?? "").replace("U+", ""), 16))).join("");
        return {
          n: (cells[0].textContent ?? "").trim(),
          sentSpan: (cells[1].textContent ?? "").trim(),
          sent: chars(cells[2]),
          viewSpan: (cells[3].textContent ?? "").trim(),
          view: chars(cells[4]),
          kind: [...tr.classList].find((c) => c.startsWith("vt-k-"))?.slice(5) ?? "",
          happened: (cells[5].textContent ?? "").trim(),
        };
      }),
    );
}

/** The rows of the views block's table of words: the word, its bytes in the view, its bytes sent, and how it was sent when that differs. */
const words = (views: Locator): Promise<string[][]> => htmlTable(wordTable(views));

/** A client of the server behind `base`, through its Connect proxy in binary protobuf, as the page makes its calls. */
const client = (base = BASE) => createClient(AnalysisService, createConnectTransport({ baseUrl: base, useBinaryFormat: true }));

/** One analysis of `text` with `steps` and the words, answered on `view` in `offsets`: the final event. */
async function analysis(text: string, steps: string[], view: number, offsets = OffsetMode.UTF8): Promise<AnalyzeProgressiveEvent> {
  let complete: AnalyzeProgressiveEvent | null = null;
  for await (const event of client().analyzeDocumentProgressive({ docId: "lesson", text, steps: [...steps, WORDS], typedResult: { view, offsets } })) {
    if (event.event.case === "complete") complete = event;
  }
  if (!complete) throw new Error("the stream ended without its final answer");
  return complete;
}

/** The text of the last view an analysis of `text` with the normalizers `steps` makes. */
async function normalized(text: string, steps: string[]): Promise<string> {
  return typedOf(await analysis(text, steps, steps.length)).rawText;
}

/** The words' spans of an answer. */
const spans = (event: AnalyzeProgressiveEvent): string[] => annotationsOf(typedOf(event), "turbo:tokens").map(spanOf).map((s) => `${s.start}..${s.end}`);

/** Why a call with `steps` is refused, or null when it is answered. */
async function refusal(steps: string[]): Promise<string | null> {
  try {
    await analysis("bank-\nnotes", steps, steps.length);
    return null;
  } catch (e) {
    if (e instanceof ConnectError) return e.message;
    throw e;
  }
}

test("the opening: Passepartout is 16 bytes as sent the first time and 12 the second, and 12 both times in the view", async () => {
  await onLesson(async (_page, { views }) => {
    await run(views);
    const rows = await words(views);
    const names = rows.filter((r) => r[0] === "Passepartout");
    assert.equal(names.length, 2, "the name twice");
    const [first, second] = names.sort((a, b) => spanIn(a[2]).start - spanIn(b[2]).start);
    assert.deepEqual([width(first[2]), width(second[2])], [16, 12]);
    assert.deepEqual([width(first[1]), width(second[1])], [12, 12]);
    says("The text above has the name Passepartout in it twice. It's twelve letters both times, but the server says that the first one is 16 bytes long and the second one 12.");
    assert.equal([..."Passepartout"].length, 12);
    says("With its two soft hyphens, the first word of this text is 16 bytes long and is not equal to `Passepartout`, so a search for the name would not find it.");
    says("In the view it is the same 12 bytes as the `Passepartout` at the end of the second line.");
  });
});

test("What normalization changes: 217 bytes sent, a view of 201, 16 fewer, ten places, and where the 16 bytes went, row by row", async () => {
  await onLesson(async (_page, { views }) => {
    await run(views);
    assert.match(await note(views), /^The server answered: 217 bytes sent, a view of 201 bytes made by turbo:normalize:chain, 10 changes, 36 words\.$/);
    assert.deepEqual(await views.locator(".vt-head .vt-bytes").allTextContents(), ["217 bytes", "201 bytes"]);
    says("The upper panel is the text you sent, all 217 bytes of it. Ten places in it are marked:");
    says("The view is 201 bytes long, 16 fewer than you sent, and this is where they went:");
    assert.equal(bytes(VIEW_TEXT), 217, "the lesson's three lines are 217 bytes");
    const said = await narrations(views);
    assert.equal(said[1], "10 places in it are not what they seem. A character that a reader cannot see is drawn as a small label.");
    assert.equal(said[2], "The server did not read this text. It read a normalized copy, called a view, of 201 bytes: 16 fewer. Here is what changed, one kind at a time.");
    // The kinds the lesson's list names, as the page labels them.
    const rows = await changes(views);
    assert.equal(rows.length, 10);
    const labels = await views.locator(".vt-upper .vt-mark .vt-label").allTextContents();
    assert.deepEqual([labels.filter((l) => l === "SHY").length, labels.filter((l) => l === "NBSP").length], [3, 4]);
    says("There are three here, in `Passepartout` and in `banknotes`.");
    says("There are four: one after `Mr.`, and three around the French quotation marks and the exclamation mark");
    // The lesson's table, row by row, against the page's rows of each kind.
    const table = LESSON.table("What normalization changes");
    const kinds: [string, string, string][] = [
      ["a soft hyphen", "\u00ad", ""],
      ["a no-break space", "\u00a0", " "],
      ["`ﬁ`", "\ufb01", "fi"],
      ["`e` and its accent", "e\u0301", "\u00e9"],
      ["`８０`", "\uff18\uff10", "80"],
    ];
    assert.equal(table.length, kinds.length + 1, "a row per kind and the total");
    let [times, fewer] = [0, 0];
    kinds.forEach(([name, sent, view], k) => {
      const [what, n, holds, less] = table[k];
      const these = rows.filter((r) => r.sent === sent);
      assert.ok(what.startsWith(`${name}, `), `row ${k + 1}: ${what}`);
      assert.equal(String(these.length), n, `${name}: times`);
      assert.equal(Number(/, (\d+) bytes$/.exec(what)?.[1]), bytes(sent), `${name}: its bytes as sent`);
      for (const r of these) {
        assert.equal(r.view, view, `${name} at ${r.sentSpan}: what the view holds`);
        assert.equal(width(r.sentSpan), bytes(sent));
        assert.equal(width(r.viewSpan), bytes(view));
      }
      assert.equal(holds === "nothing" ? "" : holds.replace(/^`|`.*$|^a /g, "").replace(/, \d+ bytes?$/, ""), view === " " ? "space" : view, `${name}: what the view holds`);
      if (holds !== "nothing") assert.equal(Number(/, (\d+) bytes?$/.exec(holds)?.[1]), bytes(view));
      const sum = these.reduce((s, r) => s + width(r.sentSpan) - width(r.viewSpan), 0);
      assert.equal(String(sum), less, `${name}: bytes fewer`);
      times += these.length;
      fewer += sum;
    });
    assert.deepEqual(table[kinds.length], ["", String(times), "", String(fewer)]);
    assert.deepEqual([times, fewer], [10, 217 - 201]);
  });
});

test("A view is a copy: the lesson's table of ten edits is the page's table of changes, cell for cell", async () => {
  await onLesson(async (_page, { views }) => {
    await run(views);
    const rows = await changes(views);
    const table = LESSON.table("A view is a copy");
    assert.deepEqual(
      rows.map((r) => [r.n, r.sentSpan, r.viewSpan]),
      table.map((r) => [r[0], r[1], r[2]]),
    );
    says("The first table under the figure lists the edits for this text, with each character's number. In short:");
    // What happened: the page's few words are the end of the lesson's, but for the accent, which the page counts.
    rows.forEach((r, k) => {
      const lesson = table[k][3].replaceAll("`", "");
      if (r.kind === "composed") {
        assert.equal(r.happened, "2 characters became 1", `row ${k + 1}`);
        assert.equal(lesson, `${r.sent[0]} and its accent became ${r.view}`, `row ${k + 1}`);
      } else assert.ok(lesson.endsWith(r.happened), `row ${k + 1}: the lesson says "${table[k][3]}", the page "${r.happened}"`);
    });
    says("`5..7` is two bytes, and `5..5` is the empty place before byte 5.");
    assert.deepEqual([rows[0].sentSpan, rows[0].viewSpan], ["5..7", "5..5"]);
  });
});

test("Map a word back to your text: filled at 49..55 and 54..61, the two names, and every word mapped back where the server puts it on view 0", async () => {
  await onLesson(async (_page, { views }) => {
    await run(views);
    const rows = await words(views);
    const filled = rows.find((r) => r[0] === "filled");
    assert.deepEqual(filled?.slice(1, 3), ["49..55", "54..61"]);
    says("The server found the word `filled` at bytes 49 to 55 of the view.");
    says("A band joins it to the same word in the text you sent, at bytes 54 to 61");
    assert.equal(spanIn("54..61").start - spanIn("49..55").start, 5);
    says("So the word starts 5 bytes later in the text you sent: 49 and 5 make 54.");
    assert.deepEqual([width("49..55"), width("54..61")], [6, 7]);
    says("so the word is 6 bytes long in the view and 7 in the text you sent.");
    // The edits before it: two soft hyphens of 2 bytes, and a no-break space of 2 that became 1.
    const edits = await changes(views);
    const before = edits.filter((e) => spanIn(e.sentSpan).end <= 54);
    assert.deepEqual(before.map((e) => e.sent), ["\u00ad", "\u00ad", "\u00a0"]);
    assert.equal(before.reduce((s, e) => s + width(e.sentSpan) - width(e.viewSpan), 0), 5);
    says("Two soft hyphens were deleted before `filled`, 4 bytes, and one no-break space of 2 bytes became a space of 1.");
    // The `i` at byte 50 of the view falls inside the edit of `ﬁ`.
    const fi = edits.find((e) => e.sent === "\ufb01");
    assert.deepEqual([fi?.sentSpan, fi?.viewSpan], ["54..57", "49..51"]);
    assert.ok(spanIn("49..51").start < 50 && 50 < spanIn("49..51").end);
    says("In the view, the letter `i` of `filled` starts at byte 50, between the two bytes that `ﬁ` became.");
    // The two names.
    const names = rows.filter((r) => r[0] === "Passepartout").map((r) => [r[1], r[2]]);
    assert.deepEqual(names.sort(), [["0..12", "0..16"], ["134..146", "146..158"]]);
    says("`Passepartout` at the start is bytes 0 to 12 of the view and bytes 0 to 16 of the text you sent");
    says("`Passepartout` in the second line is bytes 134 to 146 of the view and bytes 146 to 158 of the text you sent.");
    assert.equal(edits.filter((e) => spanIn(e.sentSpan).end <= 146).length, 9);
    assert.equal(146 - 134, 12);
    says("It has no edit inside it, so it is 12 bytes in both, and the nine edits before it moved it by 12.");
    // Every row: the view's bytes hold the word, and the bytes sent, normalized, are the word.
    const view = await normalized(VIEW_TEXT, [CLEAN]);
    assert.equal(bytes(view), 201);
    assert.equal(rows.length, 36);
    for (const [word, lower, upper, sentAs] of rows) {
      assert.equal(cut(view, spanIn(lower)), word, `${word}: its bytes in the view`);
      const sent = cut(VIEW_TEXT, spanIn(upper));
      assert.equal(sent.replaceAll("\u00ad", "").normalize("NFKC"), word, `${word}: its bytes sent, normalized`);
      assert.equal(sentAs === "" ? word : unescape(sentAs), sent, `${word}: the cell that says how it was sent`);
    }
    // The server's own mapping: with view 0 asked for, every span is the one the page mapped back.
    const server = spans(await analysis(VIEW_TEXT, [CLEAN], 0));
    const mapped = rows.map((r) => r[2]).sort((a, b) => spanIn(a).start - spanIn(b).start);
    assert.deepEqual(mapped, server);
    says("Ask for view 0, and every span comes back in the offsets of the text you sent.");
    says("The server does the same mapping when it answers on view 0.");
    // The five words written differently are the lesson's, first in the table, as the program prints them.
    assert.equal(await views.locator(".vt-caption").nth(1).textContent(), "36 words. 5 are written differently in the text you sent.");
    const printed = LESSON.fences("Optional: run it from a terminal", "text")[0];
    says("36 words, 5 of them written differently in the text sent");
    const lessonFive = printed.split("\n36 words")[1].split("\n").slice(2).filter(Boolean).map((l) => l.trim().split(/\s+/));
    assert.deepEqual(rows.slice(0, 5).map((r) => [r[2], r[1], r[0]]), lessonFive);
  });
});

test("Two steps, three views: folding counts 15 changes, the five capitals the lesson names, and Passepartout still at 0..16", async () => {
  await onLesson(async (_page, { views }) => {
    await menu(views).selectOption("yes");
    await run(views);
    assert.match(await note(views), /made by turbo:normalize:chain and turbo:normalize:case-fold, 15 changes, /);
    const rows = await changes(views);
    assert.equal(rows.length, 15);
    says("The figure counts 15 changes, the ten from before and five capitals: `P`, `M`, `F`, `L` and `P`.");
    assert.deepEqual(rows.filter((r) => r.kind === "case").map((r) => r.sent), ["P", "M", "F", "L", "P"]);
    assert.equal(rows.filter((r) => r.kind !== "case").length, 10);
    // Three views: the text, the normalized copy, and that copy in lower case.
    const event = await analysis(VIEW_TEXT, [CLEAN, FOLD], 2);
    const mapping = typedOf(event).mapping?.payload;
    assert.equal(mapping?.case === "inline" ? mapping.value.views.length : 0, 3);
    says("The answer has three views: your text, the normalized copy, and that copy in lower case.");
    const table = await words(views);
    for (const w of ["passepartout", "mr", "fogg"]) assert.ok(table.some((r) => r[0] === w), w);
    says("The words now read `passepartout`, `mr`, `fogg`.");
    const first = table.filter((r) => r[0] === "passepartout").sort((a, b) => spanIn(a[2]).start - spanIn(b[2]).start)[0];
    assert.deepEqual(first.slice(1, 3), ["0..12", "0..16"]);
    says("It is bytes 0 to 12 of the last view, and still bytes 0 to 16 of the text you sent.");
    // The server's mapping through both lists of edits agrees.
    assert.deepEqual(spans(await analysis(VIEW_TEXT, [CLEAN, FOLD], 0)), table.map((r) => r[2]).sort((a, b) => spanIn(a).start - spanIn(b).start));
  });
});

test("Choose the normalization steps: each of the six steps is served and does what the lesson's table says, and dehyphenation is not a step", async () => {
  const table = LESSON.table("Choose the normalization steps");
  const steps = table.map((r) => r[0].replaceAll("`", ""));
  assert.deepEqual(steps, ["turbo:normalize:invisible", "turbo:normalize:nfc", "turbo:normalize:nfkc", "turbo:normalize:whitespace", "turbo:normalize:case-fold", "turbo:normalize"]);
  for (const step of steps) assert.equal(await refusal([step]), null, `${step} is served`);
  // invisible: the soft hyphen, and the zero-width space beside it, draw nothing and go.
  assert.equal(await normalized("bank\u00adnotes and\u200bmore", ["turbo:normalize:invisible"]), "banknotes andmore");
  assert.ok(table[0][1].includes("the soft hyphen among them"));
  // nfc: a letter and its accent become one character, and compatibility characters stay.
  assert.equal(await normalized("se\u0301cria \ufb01 \uff18\uff10", ["turbo:normalize:nfc"]), "s\u00e9cria \ufb01 \uff18\uff10");
  assert.ok(table[1][1].startsWith("Joins a letter and its accent into one character."));
  // nfkc: the same, and ﬁ, ８０ and a no-break space as the plain characters.
  assert.equal(await normalized("se\u0301cria \ufb01 \uff18\uff10 Mr.\u00a0Fogg", ["turbo:normalize:nfkc"]), "s\u00e9cria fi 80 Mr. Fogg");
  assert.ok(table[2][1].includes("`ﬁ` with `fi`, `８０` with `80`, a no-break space with a space"));
  // whitespace: every run of spaces one plain space, the two ends trimmed, a single line break a space and a blank line one line break.
  const WS = ["turbo:normalize:whitespace"];
  assert.equal(table[3][1], "Makes every run of spaces one plain space and removes the spaces at the two ends. A single line break counts as a space, and a blank line becomes one line break.");
  assert.equal(await normalized("Fogg   paid  for  Kiouni", WS), "Fogg paid for Kiouni", "every run of spaces one plain space");
  assert.equal(await normalized("   Fogg paid for Kiouni.  ", WS), "Fogg paid for Kiouni.", "the spaces at the two ends removed");
  assert.equal(await normalized("Fogg paid\nfor Kiouni.", WS), "Fogg paid for Kiouni.", "a single line break counts as a space");
  assert.equal(await normalized("Fogg paid for Kiouni.\n\nThe elephant cost 2,000 pounds.", WS), "Fogg paid for Kiouni.\nThe elephant cost 2,000 pounds.", "a blank line becomes one line break");
  // case-fold: capitals small, and ﬁ split.
  assert.equal(await normalized("Mr. Fogg \ufb01lled", ["turbo:normalize:case-fold"]), "mr. fogg filled");
  assert.ok(table[4][1].includes("It splits `ﬁ` into `fi` too."));
  // turbo:normalize: the first, the third and the fourth in that order, as one step that makes one view.
  const one = await analysis(VIEW_TEXT, [CLEAN], 1);
  const mapping = typedOf(one).mapping?.payload;
  assert.equal(mapping?.case === "inline" ? mapping.value.views.length : 0, 2, "the text and one view");
  const three = ["turbo:normalize:invisible", "turbo:normalize:nfkc", "turbo:normalize:whitespace"];
  assert.equal(table[5][1], "The first, the third and the fourth of these, in that order, as one step that makes one view. One thing differs: a line break stays a line break.");
  assert.deepEqual([0, 2, 3].map((k) => steps[k]), three, "the first, the third and the fourth of the table");
  // On the lesson's text as one line the one step and the three in order make the same view.
  const line = VIEW_TEXT.replaceAll("\n", " ");
  assert.equal(await normalized(line, [CLEAN]), await normalized(line, three), "the lesson's text on one line");
  // On its three lines the one step keeps each line break, and the three in order turn each into a space.
  const kept = typedOf(one).rawText;
  const spaced = await normalized(VIEW_TEXT, three);
  assert.equal(kept.split("\n").length, 3, "turbo:normalize keeps the two line breaks");
  assert.ok(!spaced.includes("\n"), "the three steps in order leave no line break");
  assert.equal(kept.replaceAll("\n", " "), spaced, "the only difference is the line breaks");
  // Dehyphenation is a normalizer of the library, and not a step the server offers.
  const refused = await refusal(["turbo:normalize:dehyphenate"]);
  assert.ok(refused, "turbo:normalize:dehyphenate is refused");
  says("The library has a normalizer for it, [dehyphenation](../../docs/normalizers.md#dehyphenation), and the server does not offer it as a step.");
  assert.notEqual(await refusal(["turbo:normalize:no-such-step"]), null, "a step the server does not have is refused");
});

test("turbo:normalize:chain is the full name of turbo:normalize: the server names the view so whichever of the two is asked for", async () => {
  says("The page and the terminal program say that the view was made by `turbo:normalize:chain`. That is the full name of `turbo:normalize`, and the server answers with it whichever of the two you asked for.");
  const made: string[] = [];
  for (const step of [CLEAN, "turbo:normalize:chain"]) {
    const typed = typedOf(await analysis(VIEW_TEXT, [step], 1));
    made.push(typed.views[1]?.annotator ?? "");
    assert.equal(typed.rawText, await normalized(VIEW_TEXT, [CLEAN]), `${step} makes the same view`);
  }
  assert.deepEqual(made, ["turbo:normalize:chain", "turbo:normalize:chain"]);
  assert.ok(LESSON.fences("Optional: run it from a terminal", "text")[0].startsWith("217 bytes sent, a view of 201 bytes made by turbo:normalize:chain\n"));
});

test("The server normalizes only when you ask: the profile default-v1 reads the text as it was sent", async () => {
  says("Its ready-made pipelines, such as `default-v1`, read your text exactly as you sent it.");
  let complete: AnalyzeProgressiveEvent | null = null;
  for await (const event of client().analyzeDocumentProgressive({ docId: "lesson", text: VIEW_TEXT, profile: "default-v1", model: "tiny-bert-bundle", typedResult: {} })) {
    if (event.event.case === "complete") complete = event;
  }
  if (!complete) throw new Error("the stream ended without its final answer");
  assert.equal(typedOf(complete).rawText, VIEW_TEXT);
  assert.equal(finalOf(complete).sourceText, VIEW_TEXT);
});

test("The Mongolia made 9½ knots: the view reads 91⁄2", async () => {
  await onLesson(async (_page, { views }) => {
    const line = "The Mongolia made 9½ knots.";
    says(`put \`${line}\` in the box and click **Run**. The view reads \`91⁄2\`, because the plain form of \`½\` is \`1⁄2\``);
    await boxes(views).fill(line);
    await run(views);
    const rows = await changes(views);
    assert.equal(rows.length, 1);
    assert.deepEqual([rows[0].sent, rows[0].view], ["\u00bd", "1\u20442"]);
    const at = bytes("The Mongolia made 9");
    assert.deepEqual([rows[0].sentSpan, rows[0].viewSpan], [`${at}..${at + 2}`, `${at}..${at + 5}`]);
    const view = await normalized(line, [CLEAN]);
    assert.equal(view, "The Mongolia made 91\u20442 knots.");
    assert.ok(view.includes("91⁄2"));
    assert.match(await note(views), /^The server answered: 28 bytes sent, a view of 31 bytes/);
  });
});

test("Count in the unit your program uses: 71 bytes, 44 UTF-16 units, 43 code points, the four kinds of character, and the 14 words in all three units", async () => {
  await onLesson(async (page, { offsets }) => {
    const first = LESSON.fences("Optional: run it from a terminal", "text")[1].split("\n")[0];
    assert.equal(first, "14 words in 71 bytes, 44 UTF-16 units, 43 code points");
    assert.deepEqual([bytes(OFFSET_TEXT), OFFSET_TEXT.length, [...OFFSET_TEXT].length], [71, 44, 43]);
    const table = LESSON.table("Count in the unit your program uses", 1);
    says("Under the cells are the 14 words the server found.");
    assert.equal(table.length, 14);
    for (const [value, long, column] of [
      ["utf16", "UTF-16 units", 2],
      ["utf8", "UTF-8 bytes", 1],
      ["code-point", "code points", 3],
    ] as [string, string, number][]) {
      await menu(offsets).selectOption(value);
      await run(offsets);
      // The other two units in the page's order: bytes, UTF-16 units, code points.
      const totals = { "UTF-8 bytes": 71, "UTF-16 units": 44, "code points": 43 } as Record<string, number>;
      const others = Object.entries(totals).filter(([k]) => k !== long).map(([k, v]) => `${v} ${k === "UTF-8 bytes" ? "bytes" : k}`);
      assert.equal(await note(offsets), `The server answered in ${long}: 14 words in ${totals[long]} ${long} of text (${others.join(", ")}).`);
      const rows = await htmlTable(offsetTable(offsets));
      assert.deepEqual(rows, table, `the table of words, counted by the server in ${long}`);
      assert.equal((await offsetTable(offsets).locator("th.asked").textContent()) ?? "", `${long} (from the server)`);
      assert.equal(await offsetTable(offsets).locator("tr").first().locator("th").nth(column).getAttribute("class"), "asked");
    }
    says("The server counted in UTF-16 units, because this block asked it to.");
    // The four kinds of character: what each takes, read off the figure's reading line, one place at a time.
    await menu(offsets).selectOption("utf16");
    await run(offsets);
    const ladder = offsets.locator("svg.turbo-ladder");
    await ladder.focus();
    await page.keyboard.press("Home");
    const places: number[][] = [];
    for (let i = 0; i <= [...OFFSET_TEXT].length; i++) {
      const m = /byte (\d+), UTF-16 unit (\d+), code point (\d+)/.exec((await pointed(offsets).textContent()) ?? "");
      if (!m) throw new Error(`the reading line at ${i} reads no place`);
      places.push([Number(m[1]), Number(m[2]), Number(m[3])]);
      await page.keyboard.press("ArrowRight");
    }
    const chars = [...OFFSET_TEXT];
    const takes = (i: number): string[] => [0, 1, 2].map((u) => String(places[i + 1][u] - places[i][u]));
    const kinds = LESSON.table("Count in the unit your program uses", 0);
    assert.equal(kinds.length, 4);
    // `F`, and every other character of `Fogg paid`.
    for (let i = 0; i < "Fogg paid".length; i++) assert.deepEqual(takes(i), kinds[0].slice(1), `"${chars[i]}"`);
    assert.ok(kinds[0][0].startsWith("`F`, and every other character of `Fogg paid`"));
    assert.deepEqual(takes(chars.indexOf("£")), kinds[1].slice(1));
    assert.equal(kinds[1][0], "`£`");
    assert.deepEqual(takes(chars.indexOf("🐘")), kinds[2].slice(1));
    assert.equal(kinds[2][0], "`🐘`");
    assert.ok(kinds[3][0].startsWith("`フ`, and every other Japanese character here"));
    const japanese = chars.map((c, i) => [c, i] as [string, number]).filter(([c]) => /[\u3000-\u30ff\u4e00-\u9fff]/.test(c));
    assert.ok(japanese.length >= 12);
    for (const [c, i] of japanese) assert.deepEqual(takes(i), kinds[3].slice(1), `"${c}"`);
    says("They agree for the first ten characters and then run apart");
    assert.equal(chars.indexOf("£"), 10);
    // The prose: Fogg and paid at the same offsets in all three, and what £, the elephant and フォッグ do.
    const row = (w: string): string[] => table.find((r) => r[0] === w) ?? [];
    const starts = (w: string): number[] => row(w).slice(1).map((s) => spanIn(s).start);
    assert.deepEqual(row("Fogg").slice(1), ["0..4", "0..4", "0..4"]);
    assert.deepEqual(row("paid").slice(1), ["5..9", "5..9", "5..9"]);
    says("`Fogg` and `paid` have the same offsets in all three. `£` puts the byte count one ahead of the other two.");
    const [b2, u2, p2] = starts("2,000");
    assert.deepEqual([b2 - u2, u2 - p2], [1, 0]);
    const [bf, uf, pf] = starts("フォッグ");
    assert.deepEqual([bf - uf, uf - pf], [3, 1]);
    says("`🐘` puts it two further ahead of the UTF-16 count, and puts the UTF-16 count one ahead of the code points.");
    const [bt, ut] = starts("た");
    assert.equal(bt - ut - (bf - uf), 2 * [..."フォッグ氏は象を買っ"].length);
    says("From `フォッグ` on, every character puts the bytes two further ahead again.");
  });
});

test("the JavaScript example: the lesson's two slices give what the lesson says they give", async () => {
  await onLesson(async (page) => {
    const found = [...LESSON.prose.matchAll(/`text\.slice\((\d+), (\d+)\)` is `([^`]+)`/g)];
    assert.equal(found.length, 2, "two slices in the lesson");
    for (const [, a, b, want] of found) {
      const got = await page.evaluate(([text, x, y]) => text.slice(Number(x), Number(y)), [OFFSET_TEXT, a, b] as const);
      assert.equal(got, want, `text.slice(${a}, ${b})`);
    }
    // The first is the UTF-16 column's フォッグ, and the second the byte column's taken by mistake.
    const table = LESSON.table("Count in the unit your program uses", 1);
    const fogg = table.find((r) => r[0] === "フォッグ") ?? [];
    assert.deepEqual([`${found[0][1]}..${found[0][2]}`, `${found[1][1]}..${found[1][2]}`], [fogg[2], fogg[1]]);
  });
});

test("the lesson's two Rust programs print what the lesson says, from the commands the blocks show", async () => {
  const stack = await Stack.start();
  try {
    await onLesson(async (_page, { views, offsets }) => {
      const heading = "Optional: run it from a terminal";
      const commands = LESSON.fences(heading, "sh");
      const printed = LESSON.fences(heading, "text");
      assert.equal(commands.length, 2);
      for (const [block, example, k] of [
        [views, "views", 0],
        [offsets, "offsets", 1],
      ] as [Locator, string, number][]) {
        const shown = await shownCommand(block);
        // The block's command passes what the lesson's passes; `--fold no` is the default the lesson leaves out.
        const passed = options(shown).filter(([key, value]) => !(key === "fold" && value === "no"));
        assert.deepEqual(passed, options(commands[k].replace(/\\\n/g, " ")), `the lesson's ${example} command passes what the block's does`);
        assert.equal(await typedCommand(shown, example, stack.grpc, BIN), printed[k], `the ${example} program prints what the lesson shows`);
      }
      says("Add `--fold yes` for the second run, or name steps of your own with `--step`, one for each, in order.");
      // The step asked for by its full name: the program prints the same, `made by turbo:normalize:chain` and all.
      const full = `${await shownCommand(views)} --step 'turbo:normalize:chain'`;
      assert.equal(await typedCommand(full, "views", stack.grpc, BIN), printed[0], "the views program asked for turbo:normalize:chain");
    }, stack.url);
  } finally {
    await stack.close();
  }
});

test("Where to go next: a line of plain English is its own view, every word at the same bytes in both", async () => {
  await onLesson(async (_page, { views }) => {
    says("Type a line of plain English into the first box. The view is the text itself, and every word is at the same bytes in both.");
    await boxes(views).fill("Mr. Fogg lost twenty thousand pounds on the journey.");
    await run(views);
    assert.equal((await narrations(views))[1], "The server's view of this text is the text itself: nothing in it needed normalizing.");
    const rows = await words(views);
    assert.ok(rows.length > 0);
    for (const r of rows) assert.equal(r[1], r[2], r[0]);
  });
});

test("Where to go next: é written once as one character and once as e and its accent looks the same and counts differently", async () => {
  await onLesson(async (_page, { offsets }) => {
    says("In the second box, put `é` once as one character and once as `e\\u{301}`. The two look the same. Compare their three counts.");
    await boxes(offsets).fill("é e\\u{301}");
    await run(offsets);
    const rows = await htmlTable(offsetTable(offsets));
    assert.equal(rows.length, 2);
    // The table writes the accent by its number, as the box does.
    assert.deepEqual([rows[0][0], rows[1][0]], ["é", "e\\u{301}"]);
    assert.equal(unescape(rows[1][0]).normalize("NFC"), rows[0][0], "the same letter");
    const widthsOf = (r: string[]): number[] => r.slice(1).map(width);
    assert.deepEqual(widthsOf(rows[0]), [2, 1, 1], "é as one character");
    assert.deepEqual(widthsOf(rows[1]), [3, 2, 2], "e and its accent");
    await seek(offsets, 0);
    assert.ok(((await narration(offsets).textContent()) ?? "").length > 0);
  });
});

test("U+FEFF is a character at the start of the text and at the start of an edit", async () => {
  await onLesson(async (_page, { views, offsets }) => {
    await boxes(views).fill("\\u{FEFF}Fo\\u{FEFF}gg");
    await run(views);
    assert.deepEqual((await changes(views)).map((c) => [c.sentSpan, c.sent, c.viewSpan, c.view]), [
      ["0..3", "\ufeff", "0..0", ""],
      ["5..8", "\ufeff", "2..2", ""],
    ]);
    await boxes(offsets).fill("\\u{FEFF}🚢 Fogg");
    await run(offsets);
    assert.deepEqual((await htmlTable(offsetTable(offsets))).at(-1), ["Fogg", "8..12", "4..8", "3..7"]);
  });
});
