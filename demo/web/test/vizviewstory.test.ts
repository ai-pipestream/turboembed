// The frames of the `run views` figure (viz/viewstory.ts) with no page:
// the lesson's sample word for word, the folded sample's kinds, and each
// variant (no change, no word written differently, no word at all), with
// what a focused word or change reads. The documents are built as
// viewDoc builds them from the server's answer, with the edits and word
// spans the development server gave for the lesson's text.

import { test } from "node:test";
import assert from "node:assert/strict";
import type { Step, ViewDoc } from "../src/learn/viewdoc.js";
import { CLEAN, FOLD } from "../src/learn/viewdoc.js";
import { changeReads, changesOf, faceOf, kindsOf, labelText, lowerTitle, panelText, story, walk, wordReads } from "../src/viz/viewstory.js";
import { mapSpan, marks, type Edit, type Span, type View } from "../src/viz/views.js";

const enc = new TextEncoder();
const dec = new TextDecoder();

export const SAMPLE = [
  "Passe\u00adpar\u00adtout packed the carpet bag, and Mr.\u00a0Fogg \ufb01lled it with bank\u00adnotes.",
  "\u00ab\u00a0Le tour du monde en quatre-vingts jours\u00a0!\u00a0\u00bb s\u2019e\u0301cria Passepartout.",
  "フォッグ氏は８０日間で世界を一周した。",
].join("\n");

/** The edits of `turbo:normalize` on the sample: (parent start, parent width, child start, child width). */
export const CLEAN_RUNS: [number, number, number, number][] = [
  [5, 2, 5, 0],
  [10, 2, 8, 0],
  [47, 2, 43, 1],
  [54, 3, 49, 2],
  [74, 2, 68, 0],
  [85, 2, 77, 1],
  [126, 2, 117, 1],
  [129, 2, 119, 1],
  [138, 3, 127, 2],
  [178, 6, 166, 2],
];

/** The 36 words the server found in the view, by their bytes there. */
export const WORD_SPANS: [number, number][] = [
  [0, 12], [13, 19], [20, 23], [24, 30], [31, 34], [36, 39], [40, 42], [44, 48], [49, 55], [56, 58], [59, 63], [64, 73],
  [78, 80], [81, 85], [86, 88], [89, 94], [95, 97], [98, 104], [105, 111], [112, 117], [123, 133], [134, 146],
  [148, 160], [160, 163], [163, 166], [166, 168], [168, 171], [171, 174], [174, 177], [177, 180], [180, 183], [183, 186], [186, 189], [189, 192], [192, 195], [195, 198],
];

const edits = (runs: [number, number, number, number][]): Edit[] => runs.map(([ps, pw, cs, cw]) => ({ parent: { start: ps, end: ps + pw }, child: { start: cs, end: cs + cw } }));

/** A view's text made from its parent's by its edits; `to` gives each edit's new text. */
function apply(parent: string, es: Edit[], to: (old: string) => string): string {
  const b = enc.encode(parent);
  let out = "";
  let at = 0;
  for (const e of es) {
    out += dec.decode(b.subarray(at, e.parent.start)) + to(dec.decode(b.subarray(e.parent.start, e.parent.end)));
    at = e.parent.end;
  }
  return out + dec.decode(b.subarray(at));
}

/** The normalization step's work on one edit, as the server does it. */
const cleaned = (old: string): string => (/^[\u00ad\u200b]+$/.test(old) ? "" : /^\s+$/.test(old) ? " " : old.normalize("NFKC"));

/**
 * A document as viewDoc reads it: `source` normalized through each step's
 * edits in turn, and the words found on the last view. With no `words`
 * the words are the runs of letters and digits of the last view.
 */
export function docOf(source: string, steps: { annotator: string; edits: Edit[]; to: (old: string) => string }[], words?: [number, number][]): ViewDoc {
  const views: View[] = [{ view: 0, instance: "", len: enc.encode(source).length, edits: [] }];
  let text = source;
  const made: Step[] = [];
  steps.forEach((s, k) => {
    text = apply(text, s.edits, s.to);
    const v = k + 1;
    views.push({ view: v, parent: v - 1, instance: k === steps.length - 1 ? "normalized" : `norm_${v}`, len: enc.encode(text).length, edits: s.edits });
    made.push({ view: v, instance: views[v].instance, annotator: s.annotator, edits: s.edits.length, bytes: views[v].len });
  });
  const last = steps.length;
  const lowB = enc.encode(text);
  const srcB = enc.encode(source);
  const spans: Span[] = words
    ? words.map(([start, end]) => ({ start, end }))
    : [...text.matchAll(/[\p{L}\p{N}]+/gu)].map((m) => {
        const start = enc.encode(text.slice(0, m.index)).length;
        return { start, end: start + enc.encode(m[0]).length };
      });
  const cut = (b: Uint8Array, s: Span): string => dec.decode(b.subarray(s.start, s.end));
  return {
    source,
    text,
    views,
    last,
    steps: made,
    marks: marks(views, 0, last),
    words: spans.map((lower) => {
      const upper = mapSpan(views, last, 0, lower);
      return { text: cut(lowB, lower), lower, upper, sent: cut(srcB, upper) };
    }),
  };
}

export const sample = (): ViewDoc => docOf(SAMPLE, [{ annotator: "turbo:normalize:chain", edits: edits(CLEAN_RUNS), to: cleaned }], WORD_SPANS);

/** The folded sample: the normalization step, then case folding of five capitals. */
export function folded(): ViewDoc {
  const fold = [0, 40, 44, 78, 134].map((at) => ({ parent: { start: at, end: at + 1 }, child: { start: at, end: at + 1 } }));
  return docOf(
    SAMPLE,
    [
      { annotator: "turbo:normalize:chain", edits: edits(CLEAN_RUNS), to: cleaned },
      { annotator: FOLD, edits: fold, to: (s) => s.toLowerCase() },
    ],
    WORD_SPANS,
  );
}

test("the sample document is the one the server gave: 217 bytes sent, 201 in the view, 10 changes, 36 words", () => {
  const d = sample();
  assert.equal(enc.encode(d.source).length, 217);
  assert.equal(enc.encode(d.text).length, 201);
  assert.equal(changesOf(d).length, 10);
  assert.equal(d.words.length, 36);
  assert.equal(d.words[0].text, "Passepartout");
  assert.deepEqual(d.words[0].upper, { start: 0, end: 16 });
  assert.deepEqual(d.words[21].upper, { start: 146, end: 158 });
  assert.equal(CLEAN, "turbo:normalize");
});

test("the lesson's eleven frames, word for word", () => {
  const frames = story(sample());
  assert.deepEqual(
    frames.map((f) => f.says),
    [
      "This is the text as it was sent: 3 lines, 217 bytes.",
      "10 places in it are not what they seem. A character that a reader cannot see is drawn as a small label.",
      "The server did not read this text. It read a normalized copy, called a view, of 201 bytes: 16 fewer. Here is what changed, one kind at a time.",
      "3 soft hyphens (U+00AD), which a reader never sees, were deleted.",
      "4 no-break spaces (U+00A0) became ordinary spaces.",
      '3 compatibility characters were replaced with plain characters: "\ufb01" (U+FB01) with "fi" and "\uff18\uff10" (U+FF18 U+FF10) with "80".',
      '1 letter that was sent as two characters, a letter and its accent, became one: "\u00e9" (U+00E9).',
      "The server found 36 words in the view.",
      '"Passepartout" is bytes 0 to 12 of the view. Mapped back through the changes, it is bytes 0 to 16 of the text you sent, where it is written "Passe\\u{AD}par\\u{AD}tout".',
      '"Passepartout" is also at bytes 134 to 146 of the view, which is bytes 146 to 158 of the text you sent, written without the hidden characters. In the view the two are the same word.',
      "Each word of the view is joined to its place in the text you sent.",
    ],
  );
});

test("the frames show the parts in order: the text, its labels, the view, each kind turning, the words, the focus", () => {
  const f = story(sample());
  assert.deepEqual(
    f.map((x) => [x.labels, x.lower, x.words]),
    [[false, false, false], [true, false, false], [true, true, false], [true, true, false], [true, true, false], [true, true, false], [true, true, false], [true, true, true], [true, true, true], [true, true, true], [true, true, true]],
  );
  assert.deepEqual(f.map((x) => x.turning), [null, null, null, "invisible", "space", "compatible", "composed", null, null, null, null]);
  assert.deepEqual(f[6].turned, ["invisible", "space", "compatible", "composed"]);
  assert.deepEqual(f[10].turned, f[6].turned);
  assert.deepEqual(f.map((x) => x.focus), [null, null, null, null, null, null, null, null, { word: 0 }, { word: 21 }, null]);
});

test("the folded sample has fifteen changes and a fifth kind, capitals, which turns last because the second step made it", () => {
  const d = folded();
  const cs = changesOf(d);
  assert.equal(cs.length, 15);
  assert.deepEqual(kindsOf(cs), ["invisible", "space", "compatible", "composed", "case"]);
  assert.deepEqual([...new Set(cs.filter((c) => c.kind === "case").map((c) => c.step))], [1]);
  assert.deepEqual(cs.filter((c) => c.kind === "case").map((c) => `${c.sent}${c.upper.start}`), ["P0", "M44", "F49", "L87", "P146"]);
  const f = story(d);
  assert.equal(f.length, 12);
  assert.deepEqual(f.map((x) => x.turning), [null, null, null, "invisible", "space", "compatible", "composed", "case", null, null, null, null]);
  assert.equal(f[7].says, "5 capital letters became small letters. The second step, turbo:normalize:case-fold, made them from the normalized copy.");
  assert.equal(f[9].says, '"passepartout" is bytes 0 to 12 of the view. Mapped back through the changes, it is bytes 0 to 16 of the text you sent, where it is written "Passe\\u{AD}par\\u{AD}tout".');
  // The second Passepartout is written with a capital as sent: it differs again.
  assert.equal(f[10].says, '"passepartout" is also at bytes 134 to 146 of the view, which is bytes 146 to 158 of the text you sent, written "Passepartout". In the view the two are the same word.');
});

test("a text with no change: the text, the view that is the text itself, the words and the last frame", () => {
  const d = docOf("Phileas Fogg left London.", [{ annotator: "turbo:normalize:chain", edits: [], to: (s) => s }]);
  const f = story(d);
  assert.deepEqual(
    f.map((x) => x.says),
    ["This is the text as it was sent: 1 line, 25 bytes.", "The server's view of this text is the text itself: nothing in it needed normalizing.", "The server found 4 words in the view.", "Each word of the view is joined to its place in the text you sent."],
  );
  assert.equal(f[1].lower, true);
  assert.equal(f[1].labels, false);
});

test("no word written differently: the first word that moves, or none", () => {
  const moved = docOf("Mr.\u00a0Fogg left.", [{ annotator: "c", edits: edits([[3, 2, 3, 1]]), to: cleaned }]);
  const f = story(moved);
  assert.equal(f[1].says, "1 place in it is not what it seems. A character that a reader cannot see is drawn as a small label.");
  assert.equal(f[2].says, "The server did not read this text. It read a normalized copy, called a view, of 14 bytes: 1 fewer. Here is what changed, one kind at a time.");
  assert.equal(f[3].says, "1 no-break space (U+00A0) became an ordinary space.");
  assert.equal(f[5].says, 'Every word is written in the view as it was sent, and only its offsets change: "Fogg" is bytes 4 to 8 of the view and bytes 5 to 9 of the text you sent.');
  assert.deepEqual(f[5].focus, { word: 1 });
  const still = docOf("Fogg left\u00a0", [{ annotator: "c", edits: edits([[9, 2, 9, 1]]), to: cleaned }]);
  const g = story(still);
  assert.equal(g[g.length - 2].says, "Every word is at the same bytes in both.");
  assert.equal(g[g.length - 2].focus, null);
});

test("a view with no word ends on the words frame", () => {
  const d = docOf("\u00ad.", [{ annotator: "c", edits: edits([[0, 2, 0, 0]]), to: cleaned }]);
  const f = story(d);
  assert.equal(f[f.length - 1].says, "The server found no word in the view.");
  assert.equal(f[1].says, "1 place in it is not what it seems. A character that a reader cannot see is drawn as a small label.");
  assert.equal(f[2].says, "The server did not read this text. It read a normalized copy, called a view, of 1 byte: 2 fewer. Here is what changed, one kind at a time.");
  assert.equal(f.length, 5);
});

test("a view that grows, and one of the same length, say so; a change with nothing hidden has no label sentence", () => {
  const grows = docOf("\ufb01 x", [{ annotator: "c", edits: edits([[0, 3, 0, 2]]), to: cleaned }]);
  assert.equal(story(grows)[1].says, "1 place in it is not what it seems.");
  // ½ (2 bytes) becomes 1⁄2 (5 bytes): the view grows.
  const half = docOf("\u00bd x", [{ annotator: "c", edits: edits([[0, 2, 0, 5]]), to: cleaned }]);
  assert.match(story(half)[2].says, /of 7 bytes: 3 more\./);
  const same = docOf("Ab", [{ annotator: FOLD, edits: edits([[0, 1, 0, 1]]), to: (s) => s.toLowerCase() }]);
  assert.match(story(same)[2].says, /of 2 bytes: the same length\./);
  assert.equal(story(same)[3].says, "1 capital letter became a small letter.");
});

test("what a focused word and a focused change read", () => {
  const d = sample();
  const cs = changesOf(d);
  assert.equal(wordReads(d.words[8]), '"filled": bytes 49 to 55 of the view, bytes 54 to 61 of the text you sent, where it is written "\ufb01lled".');
  assert.equal(wordReads(d.words[1]), '"packed": bytes 13 to 19 of the view, bytes 17 to 23 of the text you sent.');
  assert.equal(changeReads(cs[2]), "A no-break space (U+00A0) at bytes 47 to 49 of the text you sent became a space at bytes 43 to 44 of the view.");
  assert.equal(changeReads(cs[0]), "A soft hyphen (U+00AD) at bytes 5 to 7 of the text you sent was deleted: nothing stands at byte 5 of the view.");
  assert.equal(changeReads(cs[3]), '"\ufb01" (U+FB01) at bytes 54 to 57 of the text you sent became "fi" at bytes 49 to 51 of the view.');
});

test("the card has something on every frame of the sample: the first word written differently, a mark of each kind, the story's focus", () => {
  const d = sample();
  const cs = changesOf(d);
  const at = (i: number) => ({ mark: cs[i].at });
  assert.deepEqual(
    story(d).map((f) => f.card),
    [
      { focus: { word: 0 }, part: "sent" },
      { focus: { word: 0 }, part: "sent" },
      { focus: { word: 0 }, part: "both" },
      // The first soft hyphen, the first no-break space, the ligature, the accent.
      { focus: at(0), part: "both" },
      { focus: at(2), part: "both" },
      { focus: at(3), part: "both" },
      { focus: at(8), part: "both" },
      { focus: { word: 0 }, part: "both" },
      { focus: { word: 0 }, part: "both" },
      { focus: { word: 21 }, part: "both" },
      { focus: { word: 0 }, part: "both" },
    ],
  );
  assert.deepEqual([cs[0].sent, cs[2].sent, cs[3].sent, cs[8].sent], ["\u00ad", "\u00a0", "\ufb01", "e\u0301"]);
});

test("the folded sample's card: the first capital on the frame of capitals", () => {
  const d = folded();
  const cs = changesOf(d);
  const f = story(d);
  assert.deepEqual(f[7].card, { focus: { mark: cs[0].at }, part: "both" });
  assert.equal(cs[0].sent, "P");
  assert.deepEqual(f[f.length - 1].card, { focus: { word: 0 }, part: "both" });
  assert.ok(f.every((x) => x.card.focus !== null));
});

test("the card on a text with no change shows its first word, and on a view with no word shows nothing", () => {
  const plain = story(docOf("Phileas Fogg left London.", [{ annotator: "turbo:normalize:chain", edits: [], to: (s) => s }]));
  assert.deepEqual(
    plain.map((x) => x.card),
    [
      { focus: { word: 0 }, part: "sent" },
      { focus: { word: 0 }, part: "both" },
      { focus: { word: 0 }, part: "both" },
      { focus: { word: 0 }, part: "both" },
    ],
  );
  const none = story(docOf("\u00ad.", [{ annotator: "c", edits: edits([[0, 2, 0, 0]]), to: cleaned }]));
  assert.deepEqual(
    none.map((x) => x.card),
    [
      { focus: null, part: "sent" },
      { focus: null, part: "sent" },
      { focus: null, part: "both" },
      { focus: { mark: 0 }, part: "both" },
      { focus: null, part: "both" },
    ],
  );
});

test("each panel holds its own text on every frame: the text sent, then with its labels; the copy, then the view", () => {
  const d = sample();
  const cs = changesOf(d);
  const f = story(d);
  // Before the labels, the upper panel is the text as sent, character for character.
  assert.equal(panelText(d, cs, f[0], "upper"), d.source);
  // With them, each character nobody sees is its label, and the loose accent stands on its dotted circle.
  const labelled = panelText(d, cs, f[1], "upper");
  assert.ok(labelled.startsWith("PasseSHYparSHYtout packed"));
  assert.ok(labelled.includes("e\u25cc\u0301cria"));
  assert.ok(!labelled.includes("\u00ad"));
  // The lower panel on the last frame is the view, and no face it hides is in it.
  assert.equal(panelText(d, cs, f[f.length - 1], "lower"), d.text);
  assert.equal(panelText(d, cs, f[6], "lower"), d.text);
  assert.ok(!panelText(d, cs, f[5], "lower").includes("\ufb01fi"));
  assert.equal(faceOf("upper", "invisible", f[0]), "plain");
  assert.equal(faceOf("lower", "composed", f[5]), "shown");
  assert.equal(faceOf("lower", "composed", f[6]), "view");
  assert.equal(labelText("a\nb", false), "a b");
});

test("the lower panel's title by frame: not made yet, being normalized, then the view with its count", () => {
  const d = sample();
  const kinds = kindsOf(changesOf(d));
  const notYet = { title: "The view: not made yet", count: false };
  const becoming = { title: "Normalizing the text", count: false };
  const made = { title: "The view the server read", count: true };
  assert.deepEqual(
    story(d).map((x) => lowerTitle(x, kinds)),
    [notYet, notYet, becoming, becoming, becoming, becoming, made, made, made, made, made],
  );
  // With nothing to normalize, the view is the view as soon as it shows.
  const plain = docOf("Phileas Fogg left London.", [{ annotator: "turbo:normalize:chain", edits: [], to: (s) => s }]);
  assert.deepEqual(story(plain).map((x) => lowerTitle(x, []).title), ["The view: not made yet", "The view the server read", "The view the server read", "The view the server read"]);
});

test("the keys walk the words and the changes in no word, in text order", () => {
  const d = sample();
  const cs = changesOf(d);
  const steps = walk(d);
  const marks = steps.flatMap((s) => ("mark" in s ? [s.mark] : []));
  // The four no-break spaces lie between words; every other change is inside one.
  assert.equal(marks.length, 4);
  assert.ok(marks.every((m) => cs.find((c) => c.at === m)?.sent === "\u00a0"));
  assert.equal(steps.length, d.words.length + 4);
  // In text order: each step starts at or after the one before, in the text as sent.
  const startOf = (s: (typeof steps)[number]): number => ("word" in s ? d.words[s.word].upper.start : d.marks[s.mark].upper.start);
  assert.ok(steps.every((s, k) => k === 0 || startOf(s) >= startOf(steps[k - 1])));
  assert.deepEqual(steps.slice(0, 2), [{ word: 0 }, { word: 1 }]);
});
