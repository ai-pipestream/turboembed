// What `run pii` says (viz/piistory.ts) of the lesson's letter and of
// other texts that a reader may type.

import assert from "node:assert/strict";
import { test } from "node:test";
import { named, some } from "../src/viz/piinames.js";
import { cells, foundReads, HEADINGS, keyFrom, LEVELS, maskCells, maskFoot, rowReads, rowsOf, scoreReads, story, stretches, WEIGHTS, type Focus, type PiiDoc, type Tier } from "../src/viz/piistory.js";
import { plain } from "../src/viz/sentence.js";
import { found, PLACEHOLDERS, LAST_FOUR, letter, LETTER, maskedLetter, NOTHING } from "./piifixture.js";

const says = (doc: PiiDoc): string[] => story(doc).map((f) => plain(f.says));

test("the letter's story", () => {
  assert.deepEqual(says(letter()), [
    "The text has 370 characters. The server reads it with a set of rules, and no model is needed.",
    "The rules find six pieces of PII: a phone number, an e-mail address, a card number, an IBAN, a passport number and a street address.",
    "The card number and the IBAN have check digits, and they are right. “4111 1111 1111 1112” looks like a card number too, but its check digit doesn't fit, so the server leaves it alone.",
    "“123456789” alone could be anything. The label “passport number” says what it is, and the server reports a passport number.",
    "The server knows the phone number, the e-mail address and the street address by their format alone.",
    "Each kind adds points, from 1.61 for the street address to 9.26 for the card number. Together they make a score of 27.61, and 9 or more is critical.",
  ]);
  const frames = story(letter());
  assert.deepEqual(frames.map((f) => f.stage), ["text", "found", "checksum", "labelled", "format", "score"]);
  assert.deepEqual(frames.map((f) => f.lit?.join() ?? "all"), ["all", "all", "2,3", "4", "0,1,5", "all"]);
  const { wrong } = frames[2];
  assert.equal(wrong && LETTER.slice(wrong.start, wrong.end), "4111 1111 1111 1112");
});

test("the letter with its PII masked", () => {
  assert.deepEqual(says(maskedLetter("last-four", LAST_FOUR)), [
    "The server finds six pieces of PII in the text. The score is 27.61.",
    "Every letter and digit of the PII becomes a star, but the last four digits of a card number stay.",
    "Now the server reads the new text. It finds nothing, and the score is 0.",
  ]);
  assert.equal(says(maskedLetter("placeholders", PLACEHOLDERS))[1], "Each piece of PII becomes a placeholder: its kind and a number.");
  assert.equal(says(maskedLetter("placeholders", ["[PHONE-1]", "[EMAIL-1]", "[CARD-1]", "[CARD-1]", "[A-1]", "[B-1]"]))[1], "Each piece of PII becomes a placeholder: its kind and a number. [CARD-1] stands in two places, because the same card number was in both.");
  assert.match(says(maskedLetter("placeholders", ["[PHONE-1]", "[EMAIL-1]", "[EMAIL-1]", "[EMAIL-1]", "[A-1]", "[B-1]"]))[1], / \[EMAIL-1\] stands in three places, because the same e-mail address was in each of them\.$/);
  // Two pieces with the same stars are not the same piece.
  assert.equal(says(maskedLetter("stars", ["****", "****", "*", "*", "*", "*"]))[1], "Every letter and digit of the PII becomes a star. Spaces stay, and so do characters such as + and @.");
  const still = maskedLetter("stars", LAST_FOUR);
  still.masked!.risk = { score: 1.6147099, level: "low", kinds: [{ kind: "email", severity: "medium", mentions: 1, weighted: 0.75, points: 1.6147099 }] };
  assert.equal(says(still)[2], "Now the server reads the new text. It still finds an e-mail address, and the score is 1.61.");
});

test("a text with one piece, and with none", () => {
  const text = "Write to fogg@example.com.";
  const one: PiiDoc = { text, found: [found(text, "fogg@example.com", "email", "format")], risk: { score: 1.6147099, level: "low", kinds: [{ kind: "email", severity: "medium", mentions: 1, weighted: 0.75, points: 1.6147099 }] } };
  assert.deepEqual(says(one).slice(1), [
    "The rules find one piece of PII: an e-mail address.",
    "The server knows the e-mail address by its format alone.",
    "The e-mail address adds 1.61 points. The score is 1.61, and less than 3 is low.",
  ]);
  const none = (words: string): PiiDoc => ({ text: words, found: [], risk: NOTHING });
  assert.equal(says(none("a"))[0], "The text has 1 character. The server reads it with a set of rules, and no model is needed.");
  assert.deepEqual(says(none("Phileas Fogg was here.")).slice(1), ["The rules find nothing in it, so the score is 0."]);
  assert.deepEqual(says(none("My card is 4111 1111 1111 1112.")).slice(1), ["The rules find nothing in it, so the score is 0. “4111 1111 1111 1112” looks like a card number, but its check digit doesn't fit, so the server leaves it alone."]);
  assert.match(says(none("My IBAN is GB83 WEST 1234 5698 7654 32."))[1], /looks like an IBAN, but its check digits don't fit, so the server leaves it alone\.$/);
  assert.deepEqual(says({ ...none("Nothing."), masked: { mask: "stars", text: "Nothing.", edits: [], risk: NOTHING } }), ["The server finds nothing in the text, so it changes nothing."]);
});

/** What one piece counts, by how the server knows it (docs/pii.md). */
const COUNTS: Record<Tier, number> = { format: 0.75, labelled: 0.85, checksum: 0.9, "labelled-checksum": 1 };

/** A text in which the server finds these pieces, each with the points of its kind and with its label. */
function textWith(text: string, ...its: [word: string, kind: string, tier: Tier, points: number, label?: string][]): PiiDoc {
  const kinds = its.filter(([, kind], i) => its.findIndex((other) => other[1] === kind) === i);
  const score = kinds.reduce((sum, [, , , points]) => sum + points, 0);
  return {
    text,
    found: its.map(([word, kind, tier, , label]) => found(text, word, kind, tier, label)),
    risk: { score, level: score < 3 ? "low" : score < 9 ? "medium" : "critical", kinds: kinds.map(([, kind, tier, points]) => ({ kind, severity: "critical", mentions: 1, weighted: COUNTS[tier], points })) },
  };
}

test("a text with two kinds names the points of both", () => {
  const doc = textWith("4111 1111 1111 1111 or GB82 WEST 1234 5698 7654 32", ["4111 1111 1111 1111", "card", "checksum", 9.26], ["GB82 WEST 1234 5698 7654 32", "iban", "checksum", 4.63]);
  assert.equal(says(doc).pop(), "Each kind adds points: 4.63 for the IBAN and 9.26 for the card number. Together they make a score of 13.89, and 9 or more is critical.");
});

test("kinds that add the same are not named one by one", () => {
  const doc = textWith("fogg@example.com, 7 Savile Row", ["fogg@example.com", "email", "format", 1.6147099], ["7 Savile Row", "street-address", "format", 1.6147099]);
  assert.equal(says(doc).pop(), "Each kind adds 1.61 points. Together they make a score of 3.23, and 3 or more is medium.");
});

test("a number that is read in two ways counts twice", () => {
  const doc = textWith("IMEI 490154203237518", ["490154203237518", "imei", "labelled-checksum", 2], ["490154203237518", "card", "checksum", 9.26]);
  assert.equal(says(doc)[1], "The rules find two pieces of PII: an IMEI and a card number. “490154203237518” counts twice, as an IMEI and as a card number.");
  assert.equal(says(doc)[2], "The IMEI and the card number have check digits, and they are right.");
});

test("what a piece is checked by has its own name", () => {
  const one = (kind: string): string => says(textWith("A 1 here", ["1", kind, "checksum", 5]))[2];
  assert.equal(says(textWith("12345678Z", ["12345678Z", "es-dni", "checksum", 5]))[2], "The Spanish DNI has a check letter, and it is right.");
  assert.match(says(textWith("12345678Z or 2", ["12345678Z", "es-dni", "checksum", 5], ["2", "es-nie", "checksum", 5]))[2], /have check letters/);
  assert.match(says(textWith("1 or 12345678Z", ["1", "card", "checksum", 5], ["12345678Z", "es-dni", "checksum", 5]))[2], /have check characters/);
  assert.equal(one("card"), "The card number has a check digit, and it is right.");
  assert.equal(one("iban"), "The IBAN has two check digits, and they are right.");
  assert.equal(one("btc-address"), "The Bitcoin address has a checksum, and it is right.");
  assert.equal(one("no-fodselsnummer"), "The Norwegian national identity number has two check digits, and they are right.");
  assert.equal(one("fi-henkilotunnus"), "The Finnish personal identity code has a check character, and it is right.");
  assert.equal(one("it-codice-fiscale"), "The Italian tax code has a check letter, and it is right.");
  assert.equal(says(textWith("1 or 2", ["1", "card", "checksum", 5], ["2", "eth-address", "checksum", 5]))[2], "The card number and the Ethereum address have checksums, and they are right.");
});

test("each label goes with its own piece, and several pieces are named in the plural", () => {
  const doc = textWith(
    "Passport number 123456789, driver's licence D1234567, cards 4111 1111 1111 1111 and 5555 5555 5555 4444.",
    ["123456789", "passport-number", "labelled", 8.88, "Passport number"],
    ["D1234567", "us-drivers-licence", "labelled", 4.44, "driver's licence"],
    ["4111 1111 1111 1111", "card", "checksum", 14.85],
    ["5555 5555 5555 4444", "card", "checksum", 14.85],
  );
  assert.deepEqual([0, 1].map((i) => plain(foundReads(doc, i))), [
    "“123456789” is a passport number. The server knows it by the label “Passport number”.",
    "“D1234567” is a US driver's licence number. The server knows it by the label “driver's licence”.",
  ]);
  assert.equal(says(doc)[2], "The card numbers have check digits, and they are right.");
  assert.equal(says(doc)[3], "“123456789” alone could be anything. The label “Passport number” says what it is, and the server reports a passport number. The passport number and the US driver's licence number are known by their labels.");
});

test("a card number that something else covers keeps no digit", () => {
  const doc = textWith("Card 4111 1111 1111 1111 12/27", ["4111 1111 1111 1111", "card", "checksum", 9.26], ["1111 1111 12", "phone", "format", 1.61]);
  const now = "**** **** **** **** **";
  const masked = { ...doc, masked: { mask: "last-four" as const, text: `Card ${now}/27`, edits: [{ start: 5, end: 27, now, found: [0, 1] }], risk: { score: 0, level: "none" as const, kinds: [] } } };
  assert.equal(says(masked)[1], "Every letter and digit of the PII becomes a star, but the last four digits of a card number stay. Here the card number and the phone number overlap, so every digit in them becomes a star.");
  assert.deepEqual(stretches(masked).map((s) => s.now), ["Card ", now, "/27"]);
});

test("a number with a wrong check digit is explained whatever else is found, but not inside something else", () => {
  const wrong = textWith("Call +44 20 7946 0958 about 4111 1111 1111 1112.", ["+44 20 7946 0958", "phone", "format", 1.61]);
  assert.deepEqual(says(wrong).slice(1, 3), ["The rules find one piece of PII: a phone number.", "“4111 1111 1111 1112” looks like a card number, but its check digit doesn't fit, so the server leaves it alone."]);
  assert.deepEqual(story(wrong)[2].lit, []);
  // The server takes a part of it for a phone number, so it does not leave it alone.
  assert.ok(!/check digit/.test(says(textWith("Pay GB82 WEST 1234 5698 7654 33.", ["5698 7654 33", "phone", "format", 1.61])).join(" ")));
  // The sum is right here, and the server leaves it out for another reason.
  assert.ok(!/check digit|00000000T/.test(says(textWith("DNI 00000000T, mail fogg@example.com", ["fogg@example.com", "email", "format", 1.61])).join(" ")));
});

test("the points come from the severity and the counts", () => {
  const doc = letter();
  for (const row of rowsOf(doc)) {
    const counted = row.found.reduce((sum, i) => sum + COUNTS[doc.found[i].tier], 0);
    assert.ok(Math.abs(counted - row.risk.weighted) < 1e-6, row.kind);
    assert.ok(Math.abs(WEIGHTS[row.risk.severity] * Math.log2(1 + counted) - row.risk.points) < 1e-5, row.kind);
  }
  assert.ok(Math.abs(doc.risk.kinds.reduce((s, k) => s + k.points, 0) - doc.risk.score) < 1e-4);
  assert.equal(LEVELS.find(([name]) => name === doc.risk.level)?.[1], 9);
  const card = "Card number: one is found, which counts 0.9. The severity is critical, which weighs 10. 10 × log₂(1 + 0.9) = 9.26 points.";
  assert.equal(plain(rowReads(doc, rowsOf(doc)[2])), card);
  assert.equal(plain(scoreReads(doc)), "The score is 27.61, which is critical. A score is medium from 3, high from 6 and critical from 9.");
  assert.equal(plain(scoreReads({ ...doc, risk: NOTHING })), "The score is 0. A score is medium from 3, high from 6 and critical from 9.");
  // With a mask the bars go away in the last frame, so a row and the score say what became of them.
  const masked = maskedLetter("last-four", LAST_FOUR);
  assert.equal(plain(rowReads(masked, rowsOf(masked)[2])), `${card} The new text has none.`);
  assert.equal(plain(scoreReads(masked)), "The text scores 27.61, which is critical. The new text scores 0.");
  const mail = { kind: "email", severity: "medium" as const, mentions: 1, weighted: 0.75, points: 1.6147099 };
  masked.masked!.risk = { score: 1.6147099, level: "low", kinds: [mail] };
  assert.match(plain(rowReads(masked, rowsOf(masked)[1])), / = 1\.61 points\. In the new text it still has 1\.61\.$/);
  assert.equal(plain(scoreReads(masked)), "The text scores 27.61, which is critical. The new text scores 1.61, which is low.");
});

test("every piece has its reading", () => {
  const doc = letter();
  assert.deepEqual(doc.found.map((_, i) => plain(foundReads(doc, i))), [
    "“+44 20 7946 0958” is a phone number. The server knows it by its format alone.",
    "“fogg@example.com” is an e-mail address. The server knows it by its format alone.",
    "“4111 1111 1111 1111” is a card number. Its check digit is right.",
    "“GB82 WEST 1234 5698 7654 32” is an IBAN. Its check digits are right.",
    "“123456789” is a passport number. The server knows it by the label “passport number”.",
    "“7 Savile Row” is a street address. The server knows it by its format alone.",
  ]);
  assert.equal(plain(foundReads(maskedLetter("last-four", LAST_FOUR), 2)), "“4111 1111 1111 1111” is a card number. Its check digit is right. It becomes “**** **** **** 1111”.");
  const both = textWith("Hetu: 131052-308T", ["131052-308T", "fi-henkilotunnus", "labelled-checksum", 10, "Hetu"]);
  assert.equal(plain(foundReads(both, 0)), "“131052-308T” is a Finnish personal identity code. Its check character is right, and the label “Hetu” is there too.");
});

test("the table has every number of the picture", () => {
  const doc = letter();
  const rows = rowsOf(doc).map((r) => cells(doc, r));
  assert.deepEqual(rows[2], ["4111 1111 1111 1111", "card", "check digit", "critical, 10", "0.9", "9.26"]);
  assert.deepEqual(rows[4], ["123456789", "passport-number", "label", "critical, 10", "0.85", "8.88"]);
  for (const r of rows) assert.equal(r.length, HEADINGS.length);
  const masked = maskedLetter("placeholders", PLACEHOLDERS);
  assert.deepEqual(maskCells(masked, masked.masked!.edits[0]), ["+44 20 7946 0958", "phone", "[PHONE-1]", "1.61"]);
  assert.deepEqual(maskFoot(masked, masked.masked!.risk), ["critical, then none", "27.61, then 0"]);
  const twice = { ...masked, found: masked.found.map((f, i) => (i === 3 ? { ...f, kind: "card" } : f)) };
  assert.equal(maskCells(twice, masked.masked!.edits[3])[3], "9.26 for both");
});

test("the stretches make up both texts", () => {
  for (const doc of [letter(), maskedLetter("last-four", LAST_FOUR), maskedLetter("placeholders", PLACEHOLDERS)]) {
    const all = stretches(doc);
    assert.equal(all.map((p) => p.text).join(""), doc.text);
    assert.equal(all.map((p) => p.now).join(""), doc.masked?.text ?? doc.text);
    assert.deepEqual(all.flatMap((p) => p.found), [0, 1, 2, 3, 4, 5]);
  }
});

test("findings that cross or lie on each other are drawn once", () => {
  const text = "https://user:pass@example.com is mine";
  const doc: PiiDoc = { text, found: [found(text, "user:pass", "url-credential", "format"), found(text, "pass@example.com", "email", "format"), found(text, "example.com", "url", "format")], risk: NOTHING };
  const all = stretches(doc);
  assert.equal(all.map((p) => p.text).join(""), text);
  assert.deepEqual(all.filter((p) => p.found.length).map((p) => [p.text, p.found.join()]), [["user:pass", "0"], ["@example.com", "1,2"]]);
});

test("the keys walk the pieces", () => {
  const go = (from: Focus | null, key: string): Focus | null | undefined => keyFrom(6, 7, from, key);
  assert.deepEqual([go(null, "ArrowRight"), go({ piece: 5 }, "ArrowRight"), go({ piece: 0 }, "ArrowLeft"), go({ piece: 3 }, "Home"), go(null, "End")], [0, 5, 0, 0, 5].map((piece) => ({ piece })));
  // Up and Down walk the rows, and the last one is the score.
  assert.deepEqual([go(null, "ArrowDown"), go({ piece: 3 }, "ArrowDown"), go({ row: 5 }, "ArrowDown"), go({ row: 6 }, "ArrowDown"), go({ row: 1 }, "ArrowUp"), go({ row: 0 }, "ArrowUp")], [0, 0, 6, 6, 0, 0].map((row) => ({ row })));
  assert.deepEqual([go({ row: 4 }, "ArrowRight"), go({ row: 4 }, "ArrowLeft")], [{ piece: 0 }, { piece: 0 }]);
  assert.deepEqual([go({ piece: 3 }, "Escape"), go(null, "Escape"), go({ piece: 3 }, "x"), keyFrom(0, 0, null, "ArrowRight")], [null, undefined, undefined, undefined]);
});

test("the kinds in words", () => {
  assert.deepEqual([some("card", 1), some("card", 2), some("iban", 1), some("street-address", 3), some("city", 2), some("url-credential", 2)], ["a card number", "two card numbers", "an IBAN", "three street addresses", "two cities", "two passwords in a web address"]);
  const persons = ["pl-pesel", "se-personnummer", "dk-cpr", "no-fodselsnummer", "fi-henkilotunnus", "nl-bsn", "it-codice-fiscale", "cz-rodne-cislo"];
  assert.deepEqual(persons.map((kind) => some(kind, 1)), ["a Polish PESEL number", "a Swedish personal identity number", "a Danish CPR number", "a Norwegian national identity number", "a Finnish personal identity code", "a Dutch citizen service number", "an Italian tax code", "a Czech or Slovak birth number"]);
  assert.deepEqual([some("nl-bsn", 2), named("fi-henkilotunnus", 2)], ["two Dutch citizen service numbers", "Finnish personal identity codes"]);
  // That every kind of the server has a name is held in learn-pii.test.ts.
  assert.equal(named("made-up", 2), "made-up");
});
