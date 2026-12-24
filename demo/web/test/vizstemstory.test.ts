// The story of `run stems`: what a stemmer cuts, the cards, and what a
// search finds with stems and without.
import assert from "node:assert/strict";
import { test } from "node:test";
import { listed, plain } from "../src/viz/sentence.js";
import { foundIn, groupsOf, partsOf, rows, sameWord, stemReads, stopRow, story, tally, wordReads, type StemDoc, type Word } from "../src/viz/stemstory.js";

/** Words written `Written=stem`, a stopword in brackets, with the stem left out where it is the word itself. */
function words(line: string): Word[] {
  let at = 0;
  return line.split(" ").map((part) => {
    const stop = part.startsWith("(");
    const [written, stem] = part.replace(/[()]/g, "").split("=");
    const folded = written.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "");
    const start = at;
    at += written.length + 1;
    return { start, end: start + written.length, written, folded, stem: stem ?? folded, stop };
  });
}

const doc = (text: string, asked: string, language = "English"): StemDoc => {
  const [all, search] = [words(text), words(asked)];
  return { language, text: all.map((w) => w.written).join(" "), words: all, query: search.map((w) => w.written).join(" "), asked: search };
};
const says = (d: StemDoc): string[] => story(d).map((f) => plain(f.says));

const TRAVEL = doc("(No) traveller=travel (had) travelled=travel eighty=eighti days=day (No) day (did) he=he travel", "travels=travel");

test("a word keeps the letters it shares with its stem or its lemma, and the others go or come in", () => {
  /** The parts in one line: what goes in brackets, what comes in after a plus. */
  const line = (from: string, to: string): string => partsOf(from, to).map(({ kind, text }) => (kind === "keep" ? text : kind === "cut" ? `[${text}]` : `+${text}`)).join(" ");
  assert.equal(line("travelled", "travel"), "travel [led]");
  assert.equal(line("eighty", "eighti"), "eight [y] +i");
  assert.equal(line("day", "day"), "day");
  // German spells out its umlauts, and Dutch halves a long vowel: only those letters go.
  assert.equal(line("zuege", "zug"), "zu [e] g [e]");
  assert.equal(line("maan", "man"), "ma [a] n");
  assert.equal(line("held", "hold"), "h [e] +o ld");
  assert.equal(line("found", "find"), "f [ou] +i nd");
  assert.equal(line("left", "leave"), "le [ft] +ave");
  // With little in common the rest is replaced as a whole.
  assert.equal(line("went", "go"), "[went] +go");
  assert.equal(line("mice", "mouse"), "m [ice] +ouse");
  // A letter outside the first plane is one letter.
  assert.equal(line("𝑎𝑏", "𝑎"), "𝑎 [𝑏]");
  for (const [from, to] of [["better", "well"], ["geese", "goose"], ["", "a"], ["a", ""], ["abcabc", "cab"], ["saw", "see"]]) {
    const made = (kinds: string[]): string => partsOf(from, to).filter((p) => kinds.includes(p.kind)).map((p) => p.text).join("");
    assert.deepEqual([made(["keep", "cut"]), made(["keep", "add"])], [from, to], `${from} to ${to}`);
  }
});

test("the cards have the stem with the most words first, and no stopwords", () => {
  assert.deepEqual(groupsOf(TRAVEL.words), [
    { stem: "travel", words: [1, 3, 10] },
    { stem: "day", words: [5, 7] },
    { stem: "eighti", words: [4] },
    { stem: "he", words: [9] },
  ]);
  assert.deepEqual(groupsOf(words("(to) (be)")), []);
});

test("a search finds the words written the same, or those with the same stem", () => {
  assert.deepEqual(foundIn(TRAVEL), { plain: [], stems: [1, 3, 10] });
  assert.deepEqual(foundIn(doc("travel travelled=travel", "Travel")), { plain: [0], stems: [0, 1] });
  // A stopword is found only where it is written the same, never by its stem.
  assert.deepEqual(foundIn(doc("(to) (be) question", "(to) (be)")), { plain: [0, 1], stems: [] });
  assert.deepEqual(foundIn(doc("(be) being=be", "being=be")), { plain: [1], stems: [1] });
  assert.deepEqual(foundIn(doc("a b c", "a b")).stems, [0, 1]);
});

test("the story tells each step with its numbers", () => {
  assert.deepEqual(says(TRAVEL), [
    "The text has 11 words. A search for “travels” as it is written finds none of them.",
    "4 words are stopwords: “No”, “had” and “did”. They are in nearly every text, so finding one says little.",
    "The other 7 words go on in lower case.",
    "The English stemmer cuts endings off. It changes 4 of the 7: “traveller”, for one, becomes “travel”.",
    "Words with the same stem go on the same card: 7 words, 4 cards.",
    "The search takes the same steps and becomes “travel”. Now it finds 3 words: traveller, travelled and travel.",
  ]);
  assert.deepEqual(story(TRAVEL).map((f) => f.stage), ["text", "stopwords", "words", "cut", "cards", "search"]);
});

test("one of anything is said in the singular", () => {
  assert.deepEqual(says(doc("(the) end", "ends=end")), [
    "The text has 2 words. A search for “ends” as it is written finds none of them.",
    "1 word is a stopword, “the”. It is in nearly every text, so finding it says little.",
    "One word is left, and it goes on in lower case.",
    "The English stemmer finds no ending to cut off.",
    "Words with the same stem go on the same card: 1 word, 1 card.",
    "The search takes the same steps and becomes “end”. Now it finds 1 word: end.",
  ]);
  assert.equal(says(doc("ending=end", "end"))[2], "The word goes on in lower case.");
});

test("the story quotes a word as the text has it, and names only the stopwords there are", () => {
  const ship = says(doc("(The) (and) (of) (a) Phileas=philea ship", "ship"));
  assert.equal(ship[1], "4 words are stopwords, such as “The”, “and” and “of”. They are in nearly every text, so finding one says little.");
  assert.equal(ship[3], "The English stemmer cuts endings off. It changes only “Phileas”, to “philea”.");
  // A search that is its own stem does not become anything, and a word that is there often is named once.
  assert.equal(says(doc("ship (the) ship ships=ship", "ship")).at(-1), "The search takes the same steps and stays “ship”. Now it finds 3 words: ship (2 times) and ships.");
  assert.equal(says(doc("train train", "trains=train")).at(-1), "The search takes the same steps and becomes “train”. Now it finds “train” twice.");
  assert.equal(says(doc("train train", "Train")).at(-1), "The search takes the same steps and becomes “train”. Now it finds “train” twice.");
  // A search that only loses its stopword is another one than was typed.
  assert.equal(says(doc("train train", "(the) train")).at(-1), "The search takes the same steps and becomes “train”. Now it finds “train” twice.");
  assert.equal(says(doc("train", "days=day ships=ship")).at(-1), "The search takes the same steps and becomes “day” and “ship”. No card has one of these stems, so it finds nothing.");
});

test("a stopword has a stem too, and neither the cards nor the search nor the counts use it", () => {
  const d = doc("(Very=veri) wills=will (will) trains=train trail", "(will)");
  assert.deepEqual(groupsOf(d.words), [
    { stem: "will", words: [1] },
    { stem: "train", words: [3] },
    { stem: "trail", words: [4] },
  ]);
  assert.deepEqual(foundIn(d), { plain: [2], stems: [] });
  assert.equal(says(d)[3], "The English stemmer cuts endings off. It changes 2 of the 3: “wills”, for one, becomes “will”.");
  assert.equal(plain(stemReads(d, "will")), "The stem “will”. 1 word of the text has it: wills.");
});

test("the story says what happens to the accents of the words that are left", () => {
  const third = (...folded: string[]): string => {
    const d = doc("(la) Élève Straße été", "x");
    folded.forEach((f, i) => Object.assign(d.words[i], { folded: f, stem: f }));
    return says(d)[2];
  };
  assert.equal(third("la", "eleve", "strasse", "ete"), "The other 3 words go on in lower case and without accents: “élève” becomes “eleve”.");
  // Finnish keeps its accents, and German has a spelling for its umlauts.
  assert.equal(third("la", "élève", "straße", "été"), "The other 3 words go on in lower case.");
  assert.equal(third("la", "élève", "strasse", "été"), "The other 3 words go on in lower case, and “straße” becomes “strasse”.");
  const german = doc("Züge", "x");
  Object.assign(german.words[0], { folded: "zuege", stem: "zueg" });
  assert.equal(says(german)[2], "The word goes on in lower case, and “züge” becomes “zuege”.");
  assert.equal(says(doc("Trains=train Ships=ship", "x"))[2], "Both words go on in lower case.");
  assert.equal(says(doc("night train ship", "x"))[2], "All 3 words go on in lower case.");
});

test("the story says what is missing: no stopwords, no card, nothing left of the search, nothing left of the text", () => {
  const none = says(doc("juna junan=juna", "auto", "Finnish"));
  assert.equal(none[1], "None of the words is on the list of Finnish stopwords.");
  assert.equal(none.at(-1), "The search takes the same steps and stays “auto”. No card has that stem, so it finds nothing.");
  const hamlet = says(doc("(To) (be) question", "(to) (be)"));
  assert.equal(hamlet[0], "The text has 3 words. A search for “to be” as it is written finds 2 of them.");
  assert.equal(hamlet.at(-1), "Both words of the search are stopwords. With stopwords left out, there is nothing to look for, and the search finds nothing.");
  assert.match(says(doc("(to) (be) question", "(to) (be) (to)")).at(-1) ?? "", /^All 3 words of the search are stopwords\. /);
  assert.equal(says(doc("(to) go", "(to)")).at(-1), "The search is a stopword. With stopwords left out, there is nothing to look for, and the search finds nothing.");
  assert.deepEqual(story(doc("(to) (be)", "being=be")).map((f) => f.stage), ["text", "stopwords", "search"]);
  const marks = doc("train", "x");
  assert.equal(says({ ...marks, query: "?!", asked: [] }).at(-1), "The search has no word in it, so it finds nothing.");
});

test("words are named as the text writes them, in small letters where it does so once", () => {
  const french = words("voyagé=voyag Voyage=voyag voyage=voyag Londres=londr");
  assert.deepEqual(tally(french, [0, 1, 2, 3]), [{ word: "voyagé", times: 1 }, { word: "voyage", times: 2 }, { word: "Londres", times: 1 }]);
  assert.deepEqual(tally(french, [3, 1, 2], true), [{ word: "voyage", times: 2 }, { word: "Londres", times: 1 }]);
  assert.ok(sameWord(french[1], french[2]) && !sameWord(french[0], french[1]));
  assert.equal(listed(["a"]) + listed([]) + listed(["b", "c"]) + listed(["d", "e", "f"]), "ab and cd, e and f");
});

test("the reading line says what a word's stem brings together", () => {
  assert.equal(plain(wordReads(TRAVEL, 1)), "“traveller” has the stem “travel”. 3 words of the text have it: traveller, travelled and travel. A search for the word as it is written finds 1.");
  assert.equal(plain(wordReads(TRAVEL, 4)), "“eighty” has the stem “eighti”. 1 word of the text has it: eighty.");
  assert.equal(plain(wordReads(TRAVEL, 0)), "“No” is on the list of English stopwords. The text has it twice.");
  assert.equal(plain(wordReads(TRAVEL, 2)), "“had” is on the list of English stopwords. The text has it once.");
  assert.equal(plain(wordReads(doc("(a) (A) (a)", "a"), 1)), "“A” is on the list of English stopwords. The text has it 3 times.");
  assert.equal(plain(stemReads(TRAVEL, "day")), "The stem “day”. 2 words of the text have it: days and day.");
  assert.equal(plain(stemReads(doc("day day days=day", "x"), "day")), "The stem “day”. 3 words of the text have it: day (2 times) and days.");
});

test("the table has a row for each card and one for the stopwords", () => {
  assert.deepEqual(rows(TRAVEL), [
    { stem: "travel", words: "traveller, travelled, travel", count: 3 },
    { stem: "day", words: "days, day", count: 2 },
    { stem: "eighti", words: "eighty", count: 1 },
    { stem: "he", words: "he", count: 1 },
  ]);
  assert.deepEqual(stopRow(TRAVEL), { stem: "stopwords", words: "No ×2, had, did", count: 4 });
  assert.equal(stopRow(doc("end", "end")).count, 0);
});
