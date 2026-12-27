// The frames, the sentences and the tables of `run normalize`
// (viz/normstory.ts), the sentences' parts (viz/sentence.ts) and the
// places the picture marks (viz/normplaces.ts) with no page, on the
// server's own answers for the lesson's telegram.

import { test } from "node:test";
import assert from "node:assert/strict";
import { markedIn, queryIn, sameFocus, smallestAt } from "../src/viz/normplaces.js";
import { editIn, editReads, editRows, editsCaption, foundIn, hides, hitCell, hitsOf, legible, queriesCaption, queryReads, said, shortName, standings, story, summaryLine } from "../src/viz/normstory.js";
import { code, plain, say } from "../src/viz/sentence.js";
import { docOf, SPACES_FIRST, TELEGRAM, type Answered } from "./normfixture.js";

const lesson = docOf(TELEGRAM);
const frames = story(lesson);
const text = (d: typeof lesson): string[] => story(d).map((f) => plain(f.says));
/** The document of some views and the edits between them, with queries looked for as typed. */
const typedIn = (steps: string[], texts: string[], edits: Answered["edits"], ...typed: string[]): typeof lesson => docOf({ steps, texts, edits, queries: typed.map((t) => ({ typed: t, texts: [] })) }, false);
/** A text that no step changes. */
const same = (text: string, ...typed: string[]): typeof lesson => typedIn(["turbo:normalize:nfc"], [text, text], [[]], ...typed);

test("a sentence keeps its names apart, and joins the words around them", () => {
  assert.deepEqual(say`The step ${code("nfkc")} made ${5} edits.`, ["The step ", { code: "nfkc" }, " made 5 edits."]);
  assert.deepEqual(say`${say`${code("a")} ran`} and ${"b"} ran.`, [{ code: "a" }, " ran and b ran."]);
  assert.equal(plain(say`The step ${code("nfkc")} made ${5} edits.`), "The step nfkc made 5 edits.");
});

test("a query is found where its bytes are, every time and never over itself", () => {
  assert.deepEqual(hitsOf("d\u00e9tective et d\u00e9tective", "d\u00e9tective"), [{ start: 0, end: 10 }, { start: 14, end: 24 }]);
  assert.deepEqual(hitsOf("aaaa", "aa"), [{ start: 0, end: 2 }, { start: 2, end: 4 }]);
  assert.deepEqual(hitsOf("Londres", "londres"), []);
  assert.deepEqual(hitsOf("anything", ""), []);
  assert.equal(hitsOf("ab".repeat(60), "ab").length, 60);
});

test("each step of the lesson finds more of its queries", () => {
  assert.deepEqual(lesson.views.map((v) => v.bytes), [218, 213, 208, 207, 207]);
  assert.deepEqual(lesson.views.map((_, k) => foundIn(lesson, k).length), [0, 1, 4, 5, 6]);
  assert.deepEqual(lesson.queries.map((q) => hitCell(q.hits[4])), ["42..56", "196..206", "86..90", "109..121", "143..163", "8..15"]);
  assert.deepEqual(lesson.queries.map((q) => hitCell(q.sent)), ["43..59", "206..217", "89..94", "113..126", "148..172", "9..16"]);
});

test("as typed, a query with capitals is lost when the text is folded", () => {
  const typed = docOf(TELEGRAM, false);
  assert.deepEqual(typed.views.map((_, k) => foundIn(typed, k).length), [0, 1, 4, 5, 5]);
  assert.equal(text(typed)[5], `The step case-fold made 12 edits. Now "londres" is found, but "Phileas Fogg" is no longer found. That makes 5 of 6.`);
  assert.deepEqual(standings(typed, story(typed)[5])[3], { found: false, says: "lost after case-fold" });
  assert.equal(plain(queryReads(typed, 3, story(typed)[5])), `"Phileas Fogg" isn't found in this view. It was lost after case-fold.`);
  assert.equal(queriesCaption(typed), "Where each query is in each view, in bytes. The queries were looked for as you typed them.");
  // The last frame has no place to map back for it, and says so as the last view did.
  const back = story(typed).at(-1)!;
  assert.equal(plain(back.says), "This is the text as you sent it, with the 5 queries that were found mapped back to their places in it.");
  assert.deepEqual(standings(typed, back)[3], { found: false, says: "lost after case-fold" });
  assert.equal(plain(queryReads(typed, 3, back)), `"Phileas Fogg" isn't found in the last view. It was lost after case-fold.`);
});

test("a query that is found, lost and found again is said to be found after the last step that brought it back", () => {
  const doc = typedIn(["s:one", "s:two", "s:three"], ["x", "a", "x", "a"], [[[0, 1, 0, 1]], [[0, 1, 0, 1]], [[0, 1, 0, 1]]], "a");
  assert.deepEqual(story(doc).slice(0, 4).map((f) => standings(doc, f)[0].says), ["not found", "found after one", "lost after two", "found after three"]);
  assert.equal(text(doc)[2], 'The step two made 1 edit. But "a" is no longer found. That leaves 0 of 1.');
});

test("one query, two and three are counted in the words people use for them", () => {
  const first = (doc: typeof lesson): string => text(doc)[0].replace("This is the text you sent, as a screen shows it. ", "");
  assert.equal(first(same("a b c", "a")), "The query is found in it.");
  assert.equal(first(same("a b c", "x")), "The query isn't found in it.");
  assert.equal(first(same("a b c", "x", "y")), "Neither query is found in it.");
  assert.equal(first(same("a b c", "a", "x")), "1 of the 2 queries is found in it.");
  assert.equal(first(same("a b c", "a", "b")), "Both queries are found in it.");
  assert.equal(first(same("a b c", "a", "b", "c")), "All 3 queries are found in it.");
  assert.equal(text(same("a b c", "a", "b")).at(-1), "This is the text as you sent it, with both queries mapped back to their places in it.");
});

test("with the whitespace step first, the phrase over the line break is never found", () => {
  const first = docOf(SPACES_FIRST);
  assert.deepEqual(first.views.map((_, k) => foundIn(first, k).length), [0, 1, 2, 4, 5]);
  assert.ok(first.queries[4].hits.every((h) => h.length === 0));
  assert.equal(text(first).at(-1), "This is the text as you sent it, with the 5 queries that were found mapped back to their places in it.");
});

test("the frames go through the views and back to the text as sent", () => {
  assert.deepEqual(
    frames.map((f) => [f.view, f.labels, f.back]),
    [
      [0, false, false],
      [0, true, false],
      [1, true, false],
      [2, true, false],
      [3, true, false],
      [4, true, false],
      [0, true, true],
    ],
  );
  assert.deepEqual(text(lesson), [
    "This is the text you sent, as a screen shows it. None of the 6 queries is found in it.",
    "These are the same 218 bytes, with labels for the hidden characters. The dotted boxes mark what the steps will change, apart from capital letters.",
    `The step invisible made 2 edits. Now "administration" is found. That makes 1 of 6.`,
    `The step nfkc made 5 edits. Now "d\u00e9tective", "file" and "Phileas Fogg" are found. That makes 4 of 6.`,
    `The step whitespace made 2 edits. Now "mandat d'arrestation" is found. That makes 5 of 6.`,
    `The step case-fold made 12 edits. Now "londres" is found. That makes 6 of 6.`,
    "This is the text as you sent it, with all 6 queries mapped back to their places in it.",
  ]);
});

test("a plain text has nothing to label, and a text with no find has nothing to map back", () => {
  for (const shows of ["Suez", "a b", "\u0e19\u0e49\u0e33", "\u0926\u0941\u0928\u093f\u092f\u093e", "\u{1F468}\u200d\u{1F469}\u200d\u{1F467}"]) assert.equal(hides(shows), false, shows);
  for (const has of ["a\u0300", "two\nlines", "a\u00adb", "a\u00a0b", "a  b"]) assert.equal(hides(has), true, said(has));
  const plainText = docOf({ steps: ["turbo:normalize:nfc"], texts: ["Suez", "Suez"], edits: [[]], queries: [{ typed: "Aden", texts: ["Aden", "Aden"] }] });
  assert.deepEqual(text(plainText), ["This is the text you sent, as a screen shows it. The query isn't found in it.", "The step nfc found nothing to change. The query still isn't found."]);
  const there = docOf({ steps: ["turbo:normalize:nfc"], texts: ["Suez", "Suez"], edits: [[]], queries: [{ typed: "Suez", texts: ["Suez", "Suez"] }] });
  assert.deepEqual(text(there), ["This is the text you sent, as a screen shows it. The query is found in it.", "The step nfc found nothing to change. The query is still found.", "This is the text as you sent it, with the query mapped back to its place in it."]);
});

test("a row of the list says after which step its query is found", () => {
  assert.deepEqual(
    standings(lesson, frames[4]).map((s) => s.says),
    ["found after invisible", "found after nfkc", "found after nfkc", "found after nfkc", "found after whitespace", "not found"],
  );
  assert.deepEqual(
    standings(lesson, frames[6]).map((s) => s.says),
    ["bytes 43..59", "bytes 206..217", "bytes 89..94", "bytes 113..126", "bytes 148..172", "bytes 9..16"],
  );
});

test("the reading lines give a query's bytes in the view and in the text as sent", () => {
  assert.equal(plain(queryReads(lesson, 1, frames[0])), `"d\u00e9tective" isn't found in the text you sent. It is found after nfkc.`);
  assert.equal(plain(queryReads(lesson, 1, frames[3])), `"d\u00e9tective" is found at bytes 197 to 207 of this view. In the text you sent, that is bytes 206 to 217.`);
  assert.equal(plain(queryReads(lesson, 3, frames[5])), `"Phileas Fogg", normalized to "phileas fogg", is found at bytes 109 to 121 of this view. In the text you sent, that is bytes 113 to 126.`);
  assert.equal(plain(queryReads(lesson, 4, frames[6])), `"mandat d'arrestation" is bytes 143 to 163 of the last view and maps back to bytes 148 to 172 of the text you sent.`);
});

test("a query that is found more than once has its first place, and how many more there are", () => {
  const twice = docOf({ steps: ["turbo:normalize:case-fold"], texts: ["Aden, aden, ADEN", "aden, aden, aden"], edits: [[[0, 1, 0, 1], [12, 16, 12, 16]]], queries: [{ typed: "aden", texts: ["aden", "aden"] }] });
  assert.equal(queriesCaption(twice), `Where each query is in each view, in bytes. The queries went through the same steps as the text. "+2" means 2 more places.`);
  assert.deepEqual(twice.queries[0].hits.map(hitCell), ["6..10", "0..4 +2"]);
  const [, after, back] = story(twice);
  assert.equal(plain(queryReads(twice, 0, after)), `"aden" is found at bytes 0 to 4 of this view, and in 2 more places. In the text you sent, the first one is at bytes 0 to 4.`);
  assert.equal(plain(back.says), "This is the text as you sent it, with the query mapped back to its place in it.");
  assert.deepEqual(standings(twice, back), [{ found: true, says: "bytes 0..4 and 2 more" }]);
  assert.equal(summaryLine(twice), "The server answered: 16 bytes sent, 1 view made with 2 edits. The query is found in the last view.");
});

test("each place of a query has a reading of its own, mapped back to its own bytes", () => {
  // The step deletes the two soft hyphens, bytes 2..4 and 9..11.
  const doc = typedIn(["turbo:normalize:invisible"], ["fo\u00adgg fo\u00adgg", "fogg fogg"], [[[2, 4, 2, 2], [9, 11, 7, 7]]], "fogg");
  assert.deepEqual(doc.queries[0].sent, [{ start: 0, end: 6 }, { start: 7, end: 13 }]);
  const read = (frame: (typeof frames)[number]): string[] => markedIn(doc, frame).flatMap((m) => ("query" in m.focus ? [plain(queryReads(doc, 0, frame, m.focus.hit))] : []));
  const [, , after, back] = story(doc);
  assert.deepEqual(read(after), [
    '"fogg" is found at bytes 0 to 4 of this view, place 1 of 2. In the text you sent, that is bytes 0 to 6.',
    '"fogg" is found at bytes 5 to 9 of this view, place 2 of 2. In the text you sent, that is bytes 7 to 13.',
  ]);
  assert.deepEqual(read(back), [
    '"fogg" is bytes 0 to 4 of the last view and maps back to bytes 0 to 6 of the text you sent, place 1 of 2.',
    '"fogg" is bytes 5 to 9 of the last view and maps back to bytes 7 to 13 of the text you sent, place 2 of 2.',
  ]);
  // The query itself has its first place, and a place that a frame does not have is read as the query.
  const whole = '"fogg" is bytes 0 to 4 of the last view and maps back to bytes 0 to 6 of the text you sent, and in 1 more place.';
  assert.deepEqual([undefined, 7].map((hit) => plain(queryReads(doc, 0, back, hit))), [whole, whole]);
});

test("a character nobody can see is written as its escape when it is a query, and an accent on its letter is not", () => {
  const doc = typedIn(["turbo:normalize:invisible"], ["a\u00adb", "ab"], [[[1, 3, 1, 1]]], "\u00ad");
  assert.equal(text(doc)[2], 'The step invisible made 1 edit. But "\\u{AD}" is no longer found. That leaves 0 of 1.');
  assert.equal(plain(queryReads(doc, 0, story(doc)[0])), '"\\u{AD}" is found at bytes 1 to 3 of the text you sent.');
  // The letter and its accent are two characters here, and one in the query under it.
  const twice = typedIn(["turbo:normalize:nfc"], ["e\u0301", "\u00e9"], [[[0, 3, 0, 2]]], "e\u0301", "\u00e9");
  assert.equal(text(twice)[2], 'The step nfc made 1 edit. Now "\u00e9" is found, but "e\\u{301}" is no longer found. That makes 1 of 2.');
  // The signs of Hindi and Thai belong to their letters.
  const hindi = same("\u0926\u0941\u0928\u093f\u092f\u093e", "\u0926\u0941\u0928\u093f\u092f\u093e");
  assert.match(plain(queryReads(hindi, 0, story(hindi)[0])), /^"\u0926\u0941\u0928\u093f\u092f\u093e" is found at bytes 0 to 18 /);
});

test("a text written from right to left stands in the order of its bytes, and its queries keep their order in a sentence", () => {
  const doc = typedIn(["turbo:normalize:invisible"], ["\u05d0\u00ad\u05d1 \u05d2\u00ad\u05d3", "\u05d0\u05d1 \u05d2\u05d3"], [[[2, 4, 2, 2], [9, 11, 7, 7]]], "\u05d0\u05d1", "\u05d2\u05d3");
  assert.equal(text(doc)[0], "This is the text you sent, one character after another in the order of its bytes. Neither query is found in it.");
  // Each is set apart from the words around it.
  assert.equal(text(doc)[2], 'The step invisible made 2 edits. Now "\u2068\u05d0\u05d1\u2069" and "\u2068\u05d2\u05d3\u2069" are found. That makes 2 of 2.');
});

test("the edits table has every edit with what it changed and where that is in the text as sent", () => {
  const rows = editRows(lesson);
  assert.equal(rows.length, 21);
  assert.equal(editsCaption(lesson), "21 edits: 2 by invisible, 5 by nfkc, 2 by whitespace and 12 by case-fold. The places are in bytes.");
  assert.deepEqual([rows[3].before, rows[3].after, rows[3].sent], [{ start: 87, end: 90 }, { start: 86, end: 88 }, { start: 89, end: 92 }]);
  // The step for white space reads a space and a line break. The text as sent has a character between them that the first step deletes.
  assert.deepEqual([rows[8].was, rows[8].had, rows[8].sent], [" \n", " \u200b\n", { start: 154, end: 159 }]);
});

test("on the text as sent, the reading line says what is there and what a step will do to it", () => {
  const rows = editRows(lesson);
  assert.deepEqual(editReads(lesson, rows[0], 0), ["At bytes 50 to 52, the text you sent has a soft hyphen (U+00AD), and ", { code: "invisible" }, " deletes it."]);
  assert.equal(plain(editReads(lesson, rows[3], 0)), `At bytes 89 to 92, the text you sent has "\ufb01" (U+FB01), and nfkc changes it to "fi".`);
  assert.equal(plain(editReads(lesson, rows[6], 0)), `At bytes 207 to 210, the text you sent has "e" and a combining acute accent (U+0301), and nfkc changes them to "\u00e9" (U+00E9).`);
  // Two steps have a part in this one.
  assert.equal(plain(editReads(lesson, rows[8], 0)), "At bytes 154 to 159, the text you sent has a space, a zero width space (U+200B) and a line break (U+000A). The steps make a space of them.");
});

test("on a view, the reading line says what the step does, and where that is in the view and in the text as sent", () => {
  const rows = editRows(lesson);
  assert.equal(plain(editReads(lesson, rows[0], 1)), "invisible deleted a soft hyphen (U+00AD). It was at bytes 50 to 52 of the text you sent.");
  assert.deepEqual(editReads(lesson, rows[3], 2), [{ code: "nfkc" }, ` changed "\ufb01" (U+FB01) to "fi". It is at bytes 86 to 88 of this view, and was at bytes 89 to 92 of the text you sent.`]);
  assert.equal(plain(editReads(lesson, rows[8], 3)), "whitespace changed a space and a line break (U+000A) to a space. It is at bytes 149 to 150 of this view, and was at bytes 154 to 159 of the text you sent.");
  // In a view before its step, an edit is still to come.
  assert.equal(plain(editReads(lesson, rows[8], 2)), "whitespace changes a space and a line break (U+000A) to a space. They are at bytes 149 to 151 of this view, and were at bytes 154 to 159 of the text you sent.");
  assert.equal(plain(editReads(lesson, rows[9], 4)), `case-fold changed "S" to "s". It is at bytes 0 to 1 of this view, and was at bytes 0 to 1 of the text you sent.`);
});

test("a sentence names three queries, and of more than that two and how many others", () => {
  const four = docOf({ steps: ["turbo:normalize:case-fold"], texts: ["ADEN SUEZ BOMBAY LONDRES", "aden suez bombay londres"], edits: [[[0, 24, 0, 24]]], queries: ["aden", "suez", "bombay", "londres"].map((q) => ({ typed: q, texts: [q, q] })) });
  assert.equal(text(four)[1], `The step case-fold made 1 edit. Now "aden", "suez" and 2 others are found. That makes 4 of 4.`);
});

test("a run of the same character is said once, with how many, and an accent apart from its letter", () => {
  assert.equal(said("  "), "2 spaces");
  assert.equal(said("e\u0323\u0302"), `"e", a combining dot below (U+0323) and a combining circumflex (U+0302)`);
  assert.equal(said("fi"), `"fi"`);
  assert.equal(said("\u00a0\u00a0"), "2 no-break spaces (U+00A0)");
  assert.equal(said("\u200b"), "a zero width space (U+200B)");
  assert.equal(said("\u2061"), "the character U+2061");
});

test("a step's short name is the last part of its id", () => {
  assert.equal(shortName("turbo:normalize:case-fold"), "case-fold");
  assert.equal(shortName("turbo:normalize"), "normalize");
  assert.equal(shortName(""), "as sent");
});

test("the line above the figure counts bytes, views, edits and finds", () => {
  assert.equal(summaryLine(lesson), "The server answered: 218 bytes sent, 4 views made with 21 edits. All 6 queries are found in the last view.");
});

test("an edit is carried to any view, as what it was before its step and as what it became after it", () => {
  const rows = editRows(lesson);
  // The one character for fi: three bytes as sent, two letters from nfkc on.
  assert.deepEqual([0, 1, 2, 3, 4].map((v) => editIn(lesson, rows[3], v)), [
    { start: 89, end: 92 },
    { start: 87, end: 90 },
    { start: 86, end: 88 },
    { start: 86, end: 88 },
    { start: 86, end: 88 },
  ]);
  // The soft hyphen has no byte left after its step.
  assert.deepEqual(editIn(lesson, rows[0], 1), { start: 50, end: 50 });
});

test("a frame marks the edits of its own step, and the text as sent the ones to come, without the capitals", () => {
  const edits = (at: number): number => markedIn(lesson, frames[at]).filter((m) => "edit" in m.focus).length;
  assert.deepEqual(frames.map((_, k) => edits(k)), [0, 9, 2, 5, 2, 12, 9]);
  assert.deepEqual(queryIn(lesson, 1, frames[3]), [{ start: 197, end: 207 }]);
  assert.deepEqual(queryIn(lesson, 1, frames[6]), [{ start: 206, end: 217 }]);
});

test("the smallest marked place under the pointer is the one read", () => {
  const marked = markedIn(lesson, frames[3]);
  // The é of détective is an edit of nfkc, and the t after it is only in the query.
  assert.deepEqual(smallestAt(marked, { start: 198, end: 200 }), { edit: 6 });
  assert.deepEqual(smallestAt(marked, { start: 200, end: 201 }), { query: 1, hit: 0 });
  assert.equal(smallestAt(marked, { start: 0, end: 1 }), null);
  assert.ok(sameFocus({ query: 1 }, { query: 1 }) && !sameFocus({ query: 1 }, { edit: 1 }) && !sameFocus(null, { edit: 1 }) && sameFocus(null, null));
  // A query without a place means any of its places.
  assert.ok(sameFocus({ query: 1 }, { query: 1, hit: 2 }) && sameFocus({ query: 1, hit: 2 }, { query: 1 }) && !sameFocus({ query: 1, hit: 0 }, { query: 1, hit: 2 }));
  // In the order of the text, with the longer of two that start together first.
  const starts = marked.map((m) => m.span.start);
  assert.deepEqual(starts, [...starts].sort((a, b) => a - b));
  // A query that is part of one drawn character is read by pointing at that character.
  const couple = same("\u{1F468}\u200d\u{1F469} a", "\u{1F468}");
  assert.deepEqual(smallestAt(markedIn(couple, story(couple)[0]), { start: 0, end: 11 }), { query: 0, hit: 0 });
});

test("each space and backslash keeps its own label before a joiner", () => {
  for (const mark of ["\u200D", "\u200C"]) {
    const joiner = mark === "\u200D" ? "\\u{200D}" : "\\u{200C}";
    for (const space of ["\u00A0", "\u202F", "\u3000"]) {
      assert.equal(legible("a" + space + mark + "b"), "a\\u{" + space.codePointAt(0)!.toString(16).toUpperCase() + "}" + joiner + "b");
    }
    assert.equal(legible("a " + mark + "b"), "a " + joiner + "b");
    assert.equal(legible("a  " + mark + "b"), "a\\u{20}\\u{20}" + joiner + "b");
    assert.equal(legible(" " + mark), "\\u{20}" + joiner);
    assert.equal(legible("\\" + mark), "\\u{5C}" + joiner);
  }
  assert.equal(legible("दुनिया क्\u200Dष"), "दुनिया क्\\u{200D}ष");
  assert.equal(legible("🚀  \u200D"), "🚀\\u{20}\\u{20}\\u{200D}");
  assert.equal(legible("e\u0301"), "e\\u{301}");
});
