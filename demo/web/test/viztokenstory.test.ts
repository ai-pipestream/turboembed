// The frames of the `run tokens` figure with no page: the lesson's three
// samples as the development server answered them (the English paragraph
// cut for potion-base-8M, the Japanese one cut for
// potion-multilingual-128M and for potion-base-8M), every frame word for
// word, the variants of each sentence, the lanes of the pieces row, the
// reading line of a word, its close-up and the rows of both tables. The
// spans and ids are those that the lesson's own run of
// manual/examples/tokens.rs printed against that server, for each text
// and model. What the figure says marks each run of the reader's text
// (`own`); `plain` takes the marks off, as the page shows it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { closeUp, factsOf, lanesOf, noteOf, own, pictureCells, plain, sentenceTable, story, wordReads as marked, wordTable as table, wrapReads, type TokenDoc } from "../src/viz/tokenstory.js";

const wordReads = (...a: Parameters<typeof marked>): string => plain(marked(...a));
const wordTable = (d: TokenDoc): string[][] => table(d).map((r) => r.map(plain));

type W = [number, number, number];
type P = [number, number, number, number];

const doc = (text: string, model: string, sentences: [number, number][], words: W[], pieces: P[]): TokenDoc => ({
  text,
  model,
  sentences: sentences.map(([start, end]) => ({ start, end })),
  words: words.map(([start, end, sentence]) => ({ span: { start, end }, sentence })),
  pieces: pieces.map(([start, end, id, word]) => ({ span: { start, end }, id, word })),
});

const EN = "Mr. Phileas Fogg lived at No. 7, Saville Row. His new servant Passepartout carried the carpet bag with £20,000 in banknotes. The eighty-day journey began at 8.45 p.m.";
const JA = "フォッグ氏は八十日間で世界を一周した。パスパルトゥーは彼の後を追った。";

/** Sample A: the English paragraph, cut for potion-base-8M. */
export const A = doc(
  EN,
  "potion-base-8M",
  [[0, 45], [46, 125], [126, 167]],
  [
    [0, 2, 0], [4, 11, 0], [12, 16, 0], [17, 22, 0], [23, 25, 0], [26, 28, 0], [30, 31, 0], [33, 40, 0], [41, 44, 0],
    [46, 49, 1], [50, 53, 1], [54, 61, 1], [62, 74, 1], [75, 82, 1], [83, 86, 1], [87, 93, 1], [94, 97, 1], [98, 102, 1], [105, 111, 1], [112, 114, 1], [115, 124, 1],
    [126, 129, 2], [130, 136, 2], [137, 140, 2], [141, 148, 2], [149, 154, 2], [155, 157, 2], [158, 162, 2], [163, 166, 2],
  ],
  [
    [0, 2, 1726, 0], [2, 3, 18, 0], [4, 8, 5322, 1], [8, 10, 4249, 1], [10, 11, 1021, 1], [12, 15, 8672, 2], [15, 16, 1296, 2], [17, 22, 1979, 3], [23, 25, 1018, 4],
    [26, 28, 1059, 5], [28, 29, 18, 5], [30, 31, 27, 6], [31, 32, 16, 6], [33, 35, 6848, 7], [35, 40, 2083, 7], [41, 44, 4222, 8], [44, 45, 18, 8], [46, 49, 1016, 9],
    [50, 53, 1053, 10], [54, 61, 6953, 11], [62, 66, 2419, 12], [66, 68, 12705, 12], [68, 71, 7451, 12], [71, 74, 4839, 12], [75, 82, 2350, 13], [83, 86, 1002, 14],
    [87, 93, 9141, 15], [94, 97, 3530, 16], [98, 102, 1013, 17], [103, 106, 20859, 18], [106, 107, 1698, 18], [107, 108, 16, 18], [108, 111, 1205, 18], [112, 114, 1005, 19],
    [115, 119, 1930, 20], [119, 124, 19570, 20], [124, 125, 18, 20], [126, 129, 1002, 21], [130, 136, 11027, 22], [136, 137, 17, 22], [137, 140, 1160, 23], [141, 148, 3996, 24],
    [149, 154, 1217, 25], [155, 157, 1018, 26], [158, 159, 28, 27], [159, 160, 18, 27], [160, 162, 2435, 27], [163, 164, 58, 28], [164, 165, 18, 28], [165, 166, 55, 28], [166, 167, 18, 28],
  ],
);

/** The words of the Japanese sample: the same for both models. */
const JA_WORDS: W[] = [
  [0, 12, 0], [12, 15, 0], [15, 18, 0], [18, 21, 0], [21, 24, 0], [24, 27, 0], [27, 30, 0], [30, 33, 0], [33, 36, 0], [36, 39, 0], [39, 42, 0], [42, 45, 0], [45, 48, 0], [48, 51, 0], [51, 54, 0],
  [57, 78, 1], [78, 81, 1], [81, 84, 1], [84, 87, 1], [87, 90, 1], [90, 93, 1], [93, 96, 1], [96, 99, 1], [99, 102, 1],
];

/** Sample B: the Japanese sentences, cut for potion-multilingual-128M. */
export const B = doc(JA, "potion-multilingual-128M", [[0, 57], [57, 105]], JA_WORDS, [
  [0, 3, 4, 0], [0, 6, 100535, 0], [6, 9, 13449, 0], [9, 12, 21298, 0], [12, 15, 23670, 1], [15, 18, 340, 2], [18, 24, 180821, 3], [24, 30, 108791, 5], [30, 33, 505, 7],
  [33, 39, 3219, 8], [39, 42, 249, 10], [42, 48, 105024, 11], [48, 54, 2417, 13], [54, 57, 28, 14], [57, 63, 118827, 15], [63, 66, 21346, 15], [66, 69, 5281, 15], [69, 72, 5520, 15],
  [72, 75, 213966, 15], [75, 78, 4723, 15], [78, 81, 340, 16], [81, 87, 139599, 17], [87, 90, 1767, 19], [90, 93, 249, 20], [93, 96, 17409, 21], [96, 102, 6217, 22], [102, 105, 28, 23],
]);

/** Sample C: the same text, cut for potion-base-8M. */
export const C = doc(JA, "potion-base-8M", [[0, 57], [57, 105]], JA_WORDS, [
  [12, 15, 897, 1], [15, 18, 678, 2], [18, 21, 777, 3], [21, 24, 789, 4], [24, 27, 870, 5], [27, 30, 975, 6], [30, 33, 671, 7], [33, 36, 751, 8], [39, 42, 696, 10], [42, 45, 746, 11],
  [48, 51, 663, 13], [51, 54, 29193, 14], [54, 57, 642, 14], [84, 87, 677, 18], [87, 90, 852, 19], [90, 93, 696, 20], [96, 99, 669, 22], [99, 102, 29193, 23], [102, 105, 642, 23],
]);

const says = (d: TokenDoc): [string, string][] => story(d).map((f) => [f.kind, plain(f.says)]);
const END = "A token the model drops can still count toward its limit.";

test("sample A plays nine frames, each sentence word for word", () => {
  assert.deepEqual(says(A), [
    ["text", "This is the text you sent: 166 characters. The server split it three ways."],
    ["sentences", "Sentences: 3. The text has 7 punctuation marks that can end a sentence, and 3 of them do."],
    ["stops", '4 of them end no sentence: the ones after "Mr", "No", "8" and "p".'],
    ["words", "Words: 29. They cover 131 of the 166 characters: spaces and most punctuation are left out."],
    ["joins", '"eighty-day" has no space in it and is 2 words. "20,000" has a comma in it and is 1 word.'],
    ["pieces", "Subwords: 51, from the tokenizer of potion-base-8M. A model reads neither sentences nor words. It reads the subwords in its own vocabulary."],
    ["spelled", '"Passepartout" is 1 word and 4 subwords: "Pass", "ep", "art" and "out". 21 of the 29 words are 1 subword each.'],
    ["between", '7 subwords are in no word, the first of them the "." after "Mr". The model reads punctuation too.'],
    ["end", `One text, split three ways: 3 sentences, 29 words and 51 subwords. ${END}`],
  ]);
});

test("sample A's frames cut the rows in one at a time, ring the marks that end nothing, and focus the words they name", () => {
  const frames = story(A);
  assert.deepEqual(frames.map((f) => f.cutting), [null, "sentences", null, "words", null, "pieces", null, null, null]);
  assert.deepEqual(frames.map((f) => f.rows.length), [0, 1, 1, 2, 2, 3, 3, 3, 3]);
  // The full stops after "Mr", "No", "8" and "p", by character.
  assert.deepEqual(frames[2].rings, [2, 28, 158, 163]);
  assert.equal(frames[2].faint, false);
  assert.equal(frames[3].faint, true);
  assert.deepEqual(frames[8].rings, [2, 28, 158, 163]);
  assert.deepEqual(frames.map((f) => f.focus), [null, null, null, null, 22, null, 12, 0, 12]);
  assert.deepEqual(frames[7].marked, [1, 10, 12, 16, 36, 39, 50]);
});

test("sample B plays frames 0, 1, 3, 4, 5, 6, 7, 8 and 10", () => {
  assert.deepEqual(says(B), [
    ["text", "This is the text you sent: 35 characters. The server split it three ways."],
    ["sentences", "Sentences: 2. The text has 2 punctuation marks that can end a sentence, and each of them does."],
    // The text has no space, so the sentence names only what is in no word: the two full stops.
    ["words", "Words: 24. They cover 33 of the 35 characters: punctuation is left out."],
    ["joins", "The text puts no space between its words, and the server still finds 24."],
    ["pieces", "Subwords: 27, from the tokenizer of potion-multilingual-128M. A model reads neither sentences nor words. It reads the subwords in its own vocabulary."],
    ["spelled", '"パスパルトゥー" is 1 word and 6 subwords: "パス", "パ", "ル", "ト", "ゥ" and "ー". 8 of the 24 words are 1 subword each.'],
    ["between", '2 subwords are in no word, the first of them the "。" after "た". The model reads punctuation too.'],
    ["long", 'A subword can be longer than a word: "八十" covers the 2 words "八" and "十".'],
    ["end", `One text, split three ways: 2 sentences, 24 words and 27 subwords. ${END}`],
  ]);
  const frames = story(B);
  assert.equal(frames[7].focus, 3);
  assert.deepEqual(frames[7].marked, [6]);
});

test("sample C plays frames 0, 1, 3, 4, 5, 6 in its second form, 7, 9 and 10", () => {
  assert.deepEqual(says(C), [
    ["text", "This is the text you sent: 35 characters. The server split it three ways."],
    ["sentences", "Sentences: 2. The text has 2 punctuation marks that can end a sentence, and each of them does."],
    ["words", "Words: 24. They cover 33 of the 35 characters: punctuation is left out."],
    ["joins", "The text puts no space between its words, and the server still finds 24."],
    ["pieces", "Subwords: 19, from the tokenizer of potion-base-8M. A model reads neither sentences nor words. It reads the subwords in its own vocabulary."],
    ["spelled", "No word here is split into more than one subword: 17 of the 24 words are 1 subword each."],
    ["between", '2 subwords are in no word, the first of them the "。" after "た". The model reads punctuation too.'],
    ["unread", 'There are 7 words that no subword covers, starting with "フォッグ". They never reach the model.'],
    ["end", `One text, split three ways: 2 sentences, 24 words and 19 subwords. ${END}`],
  ]);
  assert.equal(story(C)[7].focus, 0);
});

test("the counts the frames rest on: covered characters, single pieces, pieces in no word and words with no piece", () => {
  const [a, b, c] = [factsOf(A), factsOf(B), factsOf(C)];
  assert.equal(a.single.length, 21);
  assert.equal(b.single.length, 8);
  assert.equal(c.single.length, 17);
  assert.equal(a.loose.length, 7);
  assert.equal(b.loose.length, 2);
  assert.deepEqual(a.unread, []);
  assert.deepEqual(b.unread, []);
  assert.deepEqual(c.unread, [0, 9, 12, 15, 16, 17, 21]);
  assert.deepEqual(a.piecesOfWord[12], [20, 21, 22, 23]);
  // No piece of sample A lies over two words.
  assert.ok(a.wordsOfPiece.every((ws) => ws.length <= 1));
  assert.deepEqual(a.wordCells[18], [104, 110]);
  assert.deepEqual(a.pieceCells[29], [103, 105]);
});

test("sample B's pieces take a second lane only where two of them share characters", () => {
  const lanes = factsOf(B).lanes;
  assert.equal(lanes[1], 1);
  assert.deepEqual(lanes.filter((l) => l > 0).length, 1);
  assert.deepEqual(lanesOf([[0, 1], [0, 2], [2, 3], [1, 3], [3, 4]]), [0, 1, 0, 2, 0]);
});

test("the reading line of a word: where it is, and from the frame pieces on what the model reads of it", () => {
  assert.equal(wordReads(A, 12, false), '"Passepartout" is word 13 of 29, in sentence 2, at bytes 62 to 74.');
  assert.equal(wordReads(A, 12, true), '"Passepartout" is word 13 of 29, in sentence 2, at bytes 62 to 74. It is 4 subwords: "Pass" 2419, "ep" 12705, "art" 7451 and "out" 4839.');
  assert.equal(wordReads(A, 8, true), '"Row" is word 9 of 29, in sentence 1, at bytes 41 to 44. It is 1 subword, "Row" 4222. The "." after it is subword 18, which the server lists with this word.');
  assert.equal(wordReads(A, 18, true), '"20,000" is word 19 of 29, in sentence 2, at bytes 105 to 111. 4 subwords cover it: "£2" 20859, "0" 1698, "," 16 and "000" 1205. "£2" starts before it.');
  assert.equal(wordReads(A, 28, true), '"p.m" is word 29 of 29, in sentence 3, at bytes 163 to 166. It is 3 subwords: "p" 58, "." 18 and "m" 55. The "." after it is subword 18, which the server lists with this word.');
  assert.equal(wordReads(B, 3, true), '"八" is word 4 of 24, in sentence 1, at bytes 18 to 21. The subword "八十" 180821 covers it, and runs on into the word after it.');
  assert.equal(wordReads(B, 4, true), '"十" is word 5 of 24, in sentence 1, at bytes 21 to 24. The subword "八十" 180821 covers it, and starts in the word before it.');
  assert.equal(wordReads(B, 14, true), '"た" is word 15 of 24, in sentence 1, at bytes 51 to 54. The subword "した" 2417 covers it, and starts in the word before it. The "。" after it is subword 28, which the server lists with this word.');
  assert.equal(wordReads(C, 0, true), '"フォッグ" is word 1 of 24, in sentence 1, at bytes 0 to 12. No subword covers it.');
  assert.equal(wordReads(C, 14, true), '"た" is word 15 of 24, in sentence 1, at bytes 51 to 54. It is 1 subword, "た" 29193. The "。" after it is subword 642, which the server lists with this word.');
  // Every word of the three samples gets a line.
  for (const d of [A, B, C]) d.words.forEach((_, k) => assert.match(wordReads(d, k, true), /^".+" is word \d+ of \d+, in sentence \d, at bytes \d+ to \d+\. (It is|The subword|\d subwords cover|No subword covers it)/));
});

test("the close-up of a word: its pieces in order, a note on one that runs past it, the pieces in no word listed with it", () => {
  assert.deepEqual(closeUp(A, 18).map((t) => [t.text, t.id, t.note, t.listed]), [
    ["£2", 20859, "starts before this word", false],
    ["0", 1698, null, false],
    [",", 16, null, false],
    ["000", 1205, null, false],
  ]);
  assert.deepEqual(closeUp(A, 0).map((t) => [t.text, t.id, t.listed]), [["Mr", 1726, false], [".", 18, true]]);
  assert.deepEqual(closeUp(B, 3).map((t) => [t.text, t.note]), [["八十", "runs on past this word"]]);
  assert.deepEqual(closeUp(C, 0), [{ text: "フォッグ", id: null, piece: null, listed: false, note: "no subword" }]);
});

test("the note line and the two tables, as the terminal program prints them", () => {
  assert.equal(noteOf(A), "The server answered: 3 sentences, 29 words and 51 subwords in 167 bytes. The subwords are those of potion-base-8M.");
  assert.deepEqual(sentenceTable(A), [["1", "0..45", "9", "17"], ["2", "46..125", "12", "20"], ["3", "126..167", "8", "14"], ["all", "167", "29", "51"]]);
  assert.deepEqual(sentenceTable(B), [["1", "0..57", "15", "14"], ["2", "57..105", "9", "13"], ["all", "105", "24", "27"]]);
  assert.deepEqual(sentenceTable(C), [["1", "0..57", "15", "13"], ["2", "57..105", "9", "6"], ["all", "105", "24", "19"]]);
  const words = wordTable(A);
  assert.equal(words.length, 29);
  assert.deepEqual(words[0], ["1", "1", "0..2", "Mr", "Mr 1726, . 18"]);
  assert.deepEqual(words[6], ["7", "1", "30..31", "7", "7 27, , 16"]);
  assert.deepEqual(words[12], ["13", "2", "62..74", "Passepartout", "Pass 2419, ep 12705, art 7451, out 4839"]);
  assert.deepEqual(words[18], ["19", "2", "105..111", "20,000", "£2 20859, 0 1698, , 16, 000 1205"]);
  assert.deepEqual(words[28], ["29", "3", "163..166", "p.m", "p 58, . 18, m 55, . 18"]);
  // A piece over two words is the first word's, and in round brackets on the line of the second.
  assert.deepEqual(wordTable(B)[3], ["4", "1", "18..21", "八", "八十 180821"]);
  assert.deepEqual(wordTable(B)[4], ["5", "1", "21..24", "十", "(八十 180821)"]);
  assert.deepEqual(wordTable(B)[9], ["10", "1", "36..39", "界", "(世界 3219)"]);
  assert.deepEqual(wordTable(B)[14], ["15", "1", "51..54", "た", "(した 2417), 。 28"]);
  assert.deepEqual(wordTable(C)[0], ["1", "1", "0..12", "フォッグ", "none"]);
  // Each run of the reader's text is set apart, the round brackets and the ids not.
  assert.deepEqual(table(B)[14].slice(3), [own("た"), `(${own("した")} 2417), ${own("。")} 28`]);
  assert.equal(story(A)[6].says.split(own("Passepartout")).length, 2);
  assert.deepEqual(wordTable(C)[14], ["15", "1", "51..54", "た", "た 29193, 。 642"]);
});

test("the variants: no mark, every mark ends one, one mark that ends nothing, one word, no word and marks with no name", () => {
  const two = doc("Hello there", "m", [[0, 11]], [[0, 5, 0], [6, 11, 0]], [[0, 5, 10, 0], [6, 11, 11, 1]]);
  assert.deepEqual(says(two), [
    ["text", "This is the text you sent: 11 characters. The server split it three ways."],
    ["sentences", "Sentences: 1. The text has no full stop, question mark or exclamation mark."],
    ["words", "Words: 2. They cover 10 of the 11 characters: the spaces are left out."],
    ["pieces", "Subwords: 2, from the tokenizer of m. A model reads neither sentences nor words. It reads the subwords in its own vocabulary."],
    ["spelled", "No word here is split into more than one subword: each of the 2 words is 1 subword."],
    ["end", `One text, split three ways: 1 sentence, 2 words and 2 subwords. ${END}`],
  ]);
  const every = doc("Go. Stop.", "m", [[0, 3], [4, 9]], [[0, 2, 0], [4, 8, 1]], [[0, 2, 1, 0], [2, 3, 2, 0], [4, 8, 3, 1], [8, 9, 2, 1]]);
  assert.equal(plain(story(every)[1].says), "Sentences: 2. The text has 2 punctuation marks that can end a sentence, and each of them does.");
  const quoted = doc('He said "Go." Then he went.', "m", [[0, 13], [14, 27]], [], []);
  assert.equal(plain(story(quoted)[1].says), "Sentences: 2. The text has 2 punctuation marks that can end a sentence, and each of them does.");
  const mr = doc("Mr. Fogg", "m", [[0, 8]], [[0, 2, 0], [4, 8, 0]], [[0, 2, 1, 0], [2, 3, 2, 0], [4, 8, 3, 1]]);
  assert.equal(plain(story(mr)[1].says), "Sentences: 1. The text has 1 punctuation mark that can end a sentence, and it does not.");
  assert.equal(plain(story(mr)[2].says), 'The one after "Mr" ends no sentence.');
  const one = doc("Fogg", "m", [[0, 4]], [[0, 4, 0]], [[0, 3, 8672, 0], [3, 4, 1296, 0]]);
  assert.deepEqual(says(one).map((s) => s[1]), [
    "This is the text you sent: 4 characters. The server split it three ways.",
    "Sentences: 1. The text has no full stop, question mark or exclamation mark.",
    "Words: 1. It covers every character of the text.",
    "Subwords: 2, from the tokenizer of m. A model reads neither sentences nor words. It reads the subwords in its own vocabulary.",
    '"Fogg" is 1 word and 2 subwords: "Fog" and "g".',
    `One text, split three ways: 1 sentence, 1 word and 2 subwords. ${END}`,
  ]);
  const none = doc("...", "m", [[0, 3]], [], [[0, 1, 18, undefined as unknown as number], [1, 2, 18, undefined as unknown as number], [2, 3, 18, undefined as unknown as number]]);
  assert.deepEqual(says(none), [
    ["text", "This is the text you sent: 3 characters. The server split it three ways."],
    ["sentences", "Sentences: 1. The text has 3 punctuation marks that can end a sentence, and 1 of them does."],
    ["stops", "2 of them end no sentence."],
    ["words", "The server found no word in this text."],
    ["pieces", "Subwords: 3, from the tokenizer of m. A model reads neither sentences nor words. It reads the subwords in its own vocabulary."],
    ["end", `One text, split three ways: 1 sentence, 0 words and 3 subwords. ${END}`],
  ]);
  const ones = doc("Mr. Fogg is here.", "m", [[0, 17]], [[0, 2, 0], [4, 8, 0], [9, 11, 0], [12, 16, 0]], [[0, 2, 1, 0], [2, 3, 2, 0], [4, 8, 3, 1], [9, 11, 4, 2], [12, 16, 5, 3], [16, 17, 2, 3]]);
  assert.equal(plain(story(ones)[1].says), "Sentences: 1. The text has 2 punctuation marks that can end a sentence, and 1 of them does.");
  assert.equal(plain(story(ones)[2].says), '1 of them ends no sentence: the one after "Mr".');
  assert.equal(plain(story(ones).find((f) => f.kind === "between")?.says ?? ""), "2 subwords are in no word, the first of them the \".\" after \"Mr\". The model reads punctuation too.");
  const lone = doc("Go home", "m", [[0, 7]], [[0, 2, 0], [3, 7, 0]], [[0, 2, 1, 0], [3, 7, 2, 1]]);
  assert.equal(plain(story(lone).find((f) => f.kind === "spelled")?.says ?? ""), "No word here is split into more than one subword: each of the 2 words is 1 subword.");
});

test("the table of words for sample A is the terminal program's table in the lesson, row for row", () => {
  const want = [
    ["1", "1", "0..2", "Mr", "Mr 1726, . 18"], ["2", "1", "4..11", "Phileas", "Phil 5322, ea 4249, s 1021"], ["3", "1", "12..16", "Fogg", "Fog 8672, g 1296"],
    ["4", "1", "17..22", "lived", "lived 1979"], ["5", "1", "23..25", "at", "at 1018"], ["6", "1", "26..28", "No", "No 1059, . 18"], ["7", "1", "30..31", "7", "7 27, , 16"],
    ["8", "1", "33..40", "Saville", "Sa 6848, ville 2083"], ["9", "1", "41..44", "Row", "Row 4222, . 18"], ["10", "2", "46..49", "His", "His 1016"], ["11", "2", "50..53", "new", "new 1053"],
    ["12", "2", "54..61", "servant", "servant 6953"], ["13", "2", "62..74", "Passepartout", "Pass 2419, ep 12705, art 7451, out 4839"], ["14", "2", "75..82", "carried", "carried 2350"],
    ["15", "2", "83..86", "the", "the 1002"], ["16", "2", "87..93", "carpet", "carpet 9141"], ["17", "2", "94..97", "bag", "bag 3530"], ["18", "2", "98..102", "with", "with 1013"],
    ["19", "2", "105..111", "20,000", "£2 20859, 0 1698, , 16, 000 1205"], ["20", "2", "112..114", "in", "in 1005"], ["21", "2", "115..124", "banknotes", "bank 1930, notes 19570, . 18"],
    ["22", "3", "126..129", "The", "The 1002"], ["23", "3", "130..136", "eighty", "eighty 11027, - 17"], ["24", "3", "137..140", "day", "day 1160"], ["25", "3", "141..148", "journey", "journey 3996"],
    ["26", "3", "149..154", "began", "began 1217"], ["27", "3", "155..157", "at", "at 1018"], ["28", "3", "158..162", "8.45", "8 28, . 18, 45 2435"], ["29", "3", "163..166", "p.m", "p 58, . 18, m 55, . 18"],
  ];
  assert.deepEqual(wordTable(A), want);
});

import { cellWidth, columnsOf, linesByCells } from "../src/viz/tokenstory.js";

test("a character's width in cells: ASCII 1, kana, kanji, the ideographic full stop and an emoji 2, a combining mark and a line break none", () => {
  assert.deepEqual(["a", "7", ".", " ", "£"].map(cellWidth), [1, 1, 1, 1, 1]);
  assert.deepEqual(["フ", "ー", "ゥ", "は", "氏", "界", "。", "🐘", "Ａ"].map(cellWidth), [2, 2, 2, 2, 2, 2, 2, 2, 2]);
  assert.deepEqual(["\u0301", "\n"].map(cellWidth), [0, 0]);
  assert.deepEqual(columnsOf([..."e\u0301フ。a"]), [0, 1, 1, 3, 5, 6]);
});

test("lines are broken by cells, so the Japanese sample is twice as wide as its characters", () => {
  const chars = [...JA];
  const cols = columnsOf(chars);
  assert.equal(cols[cols.length - 1], 70);
  // Any place may start a line here: every one fits.
  const any = chars.map(() => "may" as const);
  const ls = linesByCells(cols, [null, ...any.slice(1), null], 40);
  assert.deepEqual(ls, [[0, 20], [20, 35]]);
  assert.ok(ls.every(([a, b]) => cols[b] - cols[a] <= 40));
  // A run with no place to break is cut where the line is full, and a wide character is never split.
  assert.deepEqual(linesByCells(columnsOf([..."フォッグ"]), [null, null, null, null, null], 5), [[0, 2], [2, 4]]);
  assert.deepEqual(linesByCells(columnsOf([..."ab cd"]), [null, null, null, "may", null, null], 4), [[0, 3], [3, 5]]);
  assert.deepEqual(linesByCells(columnsOf([..."ab\ncd"]), [null, null, null, "must", null, null], 9), [[0, 3], [3, 5]]);
});

test("a subword drawn in two parts says it is one subword", () => {
  // "世界" is piece 9 of sample B; it lies under words 9 and 10.
  assert.equal(plain(wrapReads(B, factsOf(B), 8, new Set([9]))), 'The two parts of "世界" at the end of one line and the start of the next are one subword.');
  assert.equal(wrapReads(B, factsOf(B), 9, new Set([9])), wrapReads(B, factsOf(B), 8, new Set([9])));
  assert.equal(wrapReads(B, factsOf(B), 8, new Set()), "");
});

test("the picture draws at most 1,200 characters, ending at a word's end, and the lesson's texts whole", () => {
  for (const d of [A, B, C]) assert.equal(pictureCells(factsOf(d)), [...d.text].length);
  // 400 words of "word " : 2,000 characters, a word every 5.
  const text = "word ".repeat(400);
  const words: W[] = Array.from({ length: 400 }, (_, k) => [5 * k, 5 * k + 4, 0]);
  const long = doc(text, "m", [[0, 2000]], words, []);
  assert.equal(pictureCells(factsOf(long)), 1199);
  // With no word near the cap it is the cap, but never between a letter and the mark on it.
  const marks = doc(`a${"e\u0301".repeat(700)}`, "m", [[0, 2101]], [], []);
  assert.equal(pictureCells(factsOf(marks)), 1199);
  assert.equal(pictureCells(factsOf(doc("a".repeat(1300), "m", [[0, 1300]], [], []))), 1200);
});

test("a subword that starts with U+FEFF keeps it", () => {
  const d = doc("\ufeffFogg", "potion-base-8M", [[0, 7]], [[3, 7, 0]], [[0, 7, 1, 0]]);
  assert.equal(factsOf(d).textOf(d.pieces[0].span), "\ufeffFogg");
});
