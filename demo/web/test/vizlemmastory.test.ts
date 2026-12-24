// The story of `run lemmas`: the words with their stems and lemmas, where
// each one stands, and which words a stem or a lemma brings together.
import assert from "node:assert/strict";
import { test } from "node:test";
import { cells, knotsOf, lanesOf, litOf, partOf, reads, rowsOf, settle, shortOf, story, type Focus, type LemmaDoc, type LemmaWord } from "../src/viz/lemmastory.js";
import { plain } from "../src/viz/sentence.js";

/** Words written `Written/TAG>lemma=stem`, a stopword in brackets; the lemma and the stem are the word where they are left out. */
function doc(line: string): LemmaDoc {
  let at = 0;
  const words = line.split(" ").map((part): LemmaWord => {
    const m = /^\(?([^/)]+)(?:\/([A-Z]+))?(?:>([^=]+))?(?:=(.+?))?\)?$/.exec(part);
    if (!m) throw new Error(part);
    const [written, start] = [m[1], at];
    at += written.length + 1;
    return { start, end: start + written.length, written, tag: m[2] ?? "NOUN", lemma: m[3] ?? written, stem: m[4] ?? written, stop: part.startsWith("(") };
  });
  return { text: words.map((w) => w.written).join(" "), words };
}
const says = (d: LemmaDoc): string[] => story(d, lanesOf(d)).map((f) => plain(f.says));

const LEFT = doc("(He) left/VERB>leave London/PROPN (his) left/ADJ hand (He) went/VERB>go gone/VERB>go goes/VERB>go=goe");

test("a part of speech has a short name and a full one, and one that is not known keeps its own", () => {
  assert.equal(shortOf("ADJ") + partOf("ADJ") + shortOf("PROPN") + partOf("PROPN"), "adj.adjectivenameproper noun");
  assert.equal(shortOf("VERB+PART") + partOf("X"), "VERB+PARTX");
});

test("things that want the same place stand one row apart around it", () => {
  assert.deepEqual(settle([], 0), []);
  assert.deepEqual(settle([0, 1, 2], 3), [0, 1, 2]);
  assert.deepEqual(settle([2, 2, 2], 6), [1, 2, 3]);
  // Not over the top or past the end.
  assert.deepEqual(settle([0, 0], 5), [0, 1]);
  assert.deepEqual(settle([4, 4, 4], 5), [2, 3, 4]);
  for (let n = 1; n < 9; n++) {
    const wants = Array.from({ length: n }, (_, i) => Math.round(i * i * 0.4 * 10) / 10).filter((w) => w < 12);
    const at = settle(wants, 12);
    assert.ok(at.every((a, i) => a >= 0 && a <= 11 && (i === 0 || a - at[i - 1] >= 1 - 1e-9)), `${wants} -> ${at}`);
  }
});

test("a stem and a lemma stand in the middle of their words, whatever the capitals", () => {
  const rows = rowsOf(LEFT);
  assert.deepEqual(rows.map((w) => w.written), ["left", "London", "left", "hand", "went", "gone", "goes"]);
  assert.deepEqual(knotsOf(rows, "lemma").map((k) => [k.name, k.rows, k.at]), [
    ["leave", [0], 0],
    ["London", [1], 1],
    ["left", [2], 2],
    ["hand", [3], 3],
    ["go", [4, 5, 6], 5],
  ]);
  // "left" and "London" both want row 1: the one with the earlier word comes first, and they stand a row apart around it.
  const stems = knotsOf(rows, "stem");
  assert.deepEqual(stems.map((k) => k.name), ["left", "London", "hand", "went", "gone", "goe"]);
  assert.deepEqual([stems[0].rows, stems[0].at, stems[1].at], [[0, 2], 0.5, 1.5]);
  assert.equal(knotsOf(rowsOf(doc("Left/ADJ left/ADJ")), "stem").length, 1);
});

test("what lights is what a reader points at and all it is joined to", () => {
  const lanes = lanesOf(LEFT);
  const lit = (focus: Focus | null): number[][] => { const l = litOf(lanes, focus); return [[...l.stem], [...l.lemma]]; };
  assert.deepEqual(lit(null), [[], []]);
  assert.deepEqual(lit({ row: 0 }), [[0, 2], [0]]);
  assert.deepEqual(lit({ row: 4 }), [[4], [4, 5, 6]]);
  assert.deepEqual(lit({ stem: 0 }), [[0, 2], [0, 2]]);
  assert.deepEqual(lit({ lemma: 4 }), [[4, 5, 6], [4, 5, 6]]);
});

test("the story ends with a stem that two words share and a lemma that has several stems", () => {
  assert.deepEqual(says(LEFT), [
    "10 words, of which 3 are stopwords. The other 7 are listed in the order of the text.",
    "The stemmer cuts endings off. It looks at one word at a time and makes 6 stems of the 7 words.",
    "The model reads whole sentences. In one place “left” is a verb, in another an adjective.",
    "It also gives each word its lemma, the form that a dictionary lists it under: 5 lemmas.",
    "The stem “left” belongs to 2 different words here, “leave” and “left”. A search by stem cannot tell them apart.",
    "“went”, “gone” and “goes” have 3 stems and one lemma, “go”. A search by lemma finds them all.",
  ]);
  assert.deepEqual(story(LEFT, lanesOf(LEFT)).map((f) => f.focus), [null, null, null, null, { stem: 0 }, { lemma: 4 }]);
});

test("a text with neither has four frames and says nothing of them", () => {
  const plainText = doc("(the) train ship/NOUN");
  assert.deepEqual(says(plainText), [
    "3 words, of which 1 is a stopword. The other 2 are listed in the order of the text.",
    "The stemmer cuts endings off. It looks at one word at a time and makes 2 stems of the 2 words.",
    "The model reads whole sentences and says which part of speech each word is.",
    "It also gives each word its lemma, the form that a dictionary lists it under: 2 lemmas.",
  ]);
  // A word that is there twice as the same part of speech is no example of two.
  assert.equal(says(doc("train/NOUN left/VERB train/NOUN"))[2], "The model reads whole sentences and says which part of speech each word is.");
});

test("words that differ in their capitals alone are named as they are written", () => {
  const capitals = says(doc("SAILORS/NOUN>sailor saw/VERB>see sailors/NOUN>sailor=sailor"));
  assert.equal(capitals.at(-1), "“SAILORS” and “sailors” have 2 stems and one lemma, “sailor”. A search by lemma finds them all.");
});

test("a text without a stopword and a text of one word are told as they are", () => {
  assert.equal(says(doc("night train"))[0], "2 words, and none of them is a stopword. They are listed in the order of the text.");
  assert.deepEqual(says(doc("went/VERB>go")), [
    "1 word, and it is no stopword.",
    "The stemmer cuts endings off. It finds none on “went”.",
    "The model reads whole sentences and says which part of speech each word is.",
    "It also gives each word its lemma, the form that a dictionary lists it under: “go”.",
  ]);
  const one = says(doc("(he) (has) goes/VERB>go=goe"));
  assert.deepEqual(one.slice(0, 2), ["3 words, of which 2 are stopwords. One is left.", "The stemmer cuts endings off. Here it makes “goe” of “goes”."]);
});

test("the reading line says what a search finds by the stem and by the lemma", () => {
  const lanes = lanesOf(LEFT);
  const line = (focus: Focus): string => plain(reads(lanes, focus));
  assert.equal(line({ row: 0 }), "“left”, verb. By its stem, “left”, a search finds left (2 times). By its lemma, “leave”, it finds only this one.");
  assert.equal(line({ row: 6 }), "“goes”, verb. By its stem, “goe”, a search finds only this one. By its lemma, “go”, it finds went, gone and goes.");
  assert.equal(line({ stem: 0 }), "The stem “left”: 2 words have it, left (2 times). Their lemmas are “leave” and “left”.");
  assert.equal(line({ stem: 1 }), "The stem “London”: 1 word has it, London. Its lemma is “London”.");
  assert.equal(line({ lemma: 4 }), "The lemma “go”: 3 words have it, went, gone and goes. Their stems are “went”, “gone” and “goe”.");
});

test("the table has the word, its part of speech in full, its stem and its lemma", () => {
  assert.deepEqual(rowsOf(LEFT).map(cells)[0], ["left", "verb", "left", "leave"]);
});
