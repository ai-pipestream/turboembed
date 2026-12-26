// The parts of the picture of `run money`: the table of currencies held to
// the library's own (viz/dollars.ts), a text cut down to its marks
// (viz/clipping.ts), and the letters that a split flap passes (viz/drum.ts).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { clipping, type Piece } from "../src/viz/clipping.js";
import { countryLabel, countryName, currencyMany, currencyOne, dayShown, dollarOf, DOLLARS, homeOf, isDollar, isRival, lettersOf, rateShown, SIX } from "../src/viz/dollars.js";
import { lettersBetween } from "../src/viz/drum.js";
import { SAME_SIGN } from "../src/viz/moneystory.js";
import { ARTICLE, at, byDocument, inDollars } from "./moneyfixture.js";

const read = (path: string): string => new TextDecoder().decode(readFileSync(path));

test("the countries with the sign $ are those of the library", () => {
  const table = [...read("analysis/numeric/src/region/table.rs").matchAll(/\(\*b"([A-Z]{2})", \w+, \w+, Some\(\('\\u\{0024\}', code\(b"([A-Z]{3})"\)\)\)\)/g)];
  const source = read("analysis/numeric/src/region/source.rs");
  const others = [...source.matchAll(/\(\*b"([A-Z]{2})", '\$', code\(b"([A-Z]{3})"\)\)/g)];
  assert.ok(table.length > 40 && others.length > 5, `${table.length} rows and ${others.length} others`);
  assert.match(source, /\(sign, country\) == \('\$', \*b"HK"\)/);
  const want: Record<string, string[]> = {};
  for (const [country, currency] of [...table, ...others].map((m) => [m[1], m[2]]).concat([["HK", "HKD"]])) if (!want[currency]?.includes(country)) (want[currency] ??= []).push(country);
  for (const its of Object.values(want)) its.sort();
  assert.deepEqual(DOLLARS, want);
  assert.equal(SAME_SIGN, 28);
  const pesos = /const PESOS: \[Currency; \d+\] = \[(.*?)\];/s.exec(source)![1].match(/[A-Z]{3}/g)!;
  assert.deepEqual(Object.keys(DOLLARS).filter((code) => !isRival("AUD", DOLLARS[code][0])).sort(), [...pesos, "AUD"].sort());
  assert.ok(isRival("CLP", "MX"), "beside a peso another peso counts");
  assert.ok(!isRival("AUD", "DE") && !isRival("AUD", "KI"), "a country with another sign, and one with the same dollar");
});

test("the letters before a $ are those that the library reads", () => {
  const prefixes = new Map([...read("analysis/numeric/src/money/tables.rs").matchAll(/\(b"([A-Z]{1,2})\$", (?:code\(b"([A-Z]{3})"\)|(USD))\)/g)].map((m) => [m[1], m[2] ?? m[3]]));
  assert.equal(prefixes.size, 14);
  const own = Object.keys(DOLLARS).filter((code) => [...prefixes.values()].includes(code));
  for (const code of own) assert.equal(prefixes.get(lettersOf(code)), code, code);
  assert.deepEqual(own.map(lettersOf).sort(), ["A", "C", "HK", "MX", "NT", "NZ", "S", "US"]);
  assert.equal(lettersOf("BBD"), "BB");
});

test("currencies, countries, rates and days in words", () => {
  assert.deepEqual([currencyOne("KRW"), currencyMany("GBP"), currencyMany("CHF")], ["Korean won", "pounds sterling", "CHF"]);
  assert.deepEqual([countryLabel("US"), countryName("US"), countryName("AU"), countryLabel("HK"), countryLabel("??")], ["United States", "the United States", "Australia", "Hong Kong", "??"]);
  assert.deepEqual([homeOf("AUD"), dollarOf("EC"), dollarOf("DE"), isDollar("AUD"), isDollar("EUR")], ["AU", "USD", undefined, true, false]);
  assert.ok(SIX.every((country) => dollarOf(country)));
  assert.deepEqual(["0.9906825568797400", "1101.747923438064", "1", "82.26796677500903", "0.0009076498"].map(rateShown), ["0.9907", "1,101.75", "1", "82.27", "0.000908"]);
  assert.deepEqual([dayShown("2011-01-27"), dayShown("2026-12-04", true)], ["27 January 2011", "4 DEC 2026"]);
});

const NEAR = { before: 2, after: 1, whole: 40 };
/** The pieces as one line for a paragraph, a mark in brackets and a gap as its number of words. */
const shown = (text: string, words: readonly string[], reach = NEAR): string[] =>
  clipping(text, words.map((w) => at(text, w)), reach).map((pieces) => pieces.map((p: Piece) => ("gap" in p ? `<${p.gap}>` : "mark" in p ? `[${p.words}]` : p.words)).join("|"));

test("a text is cut down to the words around its marks", () => {
  assert.deepEqual(shown("It costs $5 a day.", ["$5"]), ["It costs |[$5]| a day."], "a short text is whole");
  const long = "The small old cafe at the corner of the street now sells coffee for $5 a cup to all of the people in the town.";
  assert.deepEqual(shown(long, ["$5"]), ["<12>|coffee for |[$5]| a|<9>"]);
  // The words of another sentence do not come along, and a gap of one or two words is not worth its dots.
  assert.deepEqual(shown("This is a rather long first sentence of it. Coffee is $5. And more words follow here.", ["$5"]), ["<9>|Coffee is |[$5]|.|<5>"]);
  assert.deepEqual(shown("Once there was a man who had $5 and then $6 to give away to other people here.", ["$5", "$6"]), ["<5>|who had |[$5]| and then |[$6]| to|<6>"]);
  // A paragraph with nothing marked is left out.
  assert.deepEqual(shown("A first paragraph with nothing in it at all.\n\nA second one that costs $5 now.\nBye.", ["$5"]), ["<3>|that costs |[$5]| now."]);
});

test("the clipping of the article has every mark once, in order, and its words are the article's", () => {
  for (const [doc, paragraphs] of [[byDocument(), 6], [inDollars(), 7]] as const) {
    const marks = [...doc.amounts, ...doc.names, ...(doc.dateAt ? [doc.dateAt] : [])].sort((a, b) => a.start - b.start);
    const pieces = clipping(ARTICLE, marks, { before: 4, after: 3, whole: 420 });
    assert.equal(pieces.length, paragraphs);
    assert.deepEqual(pieces.flat().flatMap((p) => ("mark" in p ? [p.mark] : [])), marks.map((_, i) => i));
    for (const p of pieces.flat()) if (!("gap" in p)) assert.ok(ARTICLE.includes(p.words), p.words);
  }
});

test("a flap passes the letters between two, three at most, and a word passes no digit", () => {
  assert.deepEqual(lettersBetween("A", "A"), ["A"]);
  assert.deepEqual(lettersBetween("A", "B"), ["A", "B"]);
  assert.deepEqual(lettersBetween("A", "D"), ["A", "B", "C", "D"]);
  const far = lettersBetween("U", "A");
  assert.equal(far.length, 5);
  assert.deepEqual([far[0], far[4]], ["U", "A"]);
  for (const [a, b] of ["UA", "SD", "DS", " W", "Z "]) assert.ok(lettersBetween(a, b).every((c) => /[A-Z ]/.test(c)), `${a} to ${b}`);
  assert.ok(lettersBetween("D", "4").length <= 5);
  // A sign that is not on the drum is reached from the blank.
  assert.deepEqual([lettersBetween("?", "?"), lettersBetween("A", "?").pop()], [["?"], "?"]);
});
