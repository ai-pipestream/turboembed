// The lesson's texts with what the server answers for them, for the tests
// of `run money`. examples/manual/tests/money.rs holds the same numbers to
// the server itself.

import { readFileSync } from "node:fs";
import type { Amount, Counted, MoneyDoc, Name, Rates, Span, Why } from "../src/viz/moneydata.js";

// build-web.sh runs the tests from the repository root.
export const ARTICLE = new TextDecoder().decode(readFileSync("demo/static/samples/texts/flood_levy.txt"));
export const TWO = "Shares rose in Toronto. Canadian retailer Orex closed at C$142.10. In New York, Apple added $3.20.";
export const AGENCY = "PERTH, Dec 24 (Reuters) - Shares of miner Orex rose 2 percent to A$14.20. Iron ore, the main export of Australia, rose to $118 a tonne.";
export const CAFE = "The cafe on Rundle Street in Adelaide sells a flat white for $5.";
/** An American text that writes `US$` once. */
export const TEXAS = "The Texas grocer Orex raised prices in Dallas. Milk is US$3.10. Bread is $4.50. It has 40 shops in Texas and in Ohio.";

/** The place of `words` in a text, the first one after `from`. */
export function at(text: string, words: string, from = 0): Span {
  const start = text.indexOf(words, from);
  if (start < 0) throw new Error(`the text has no ${words}`);
  return { start, end: start + words.length };
}

/** An amount of a text: its words, the currency of its sign, and what the evidence makes of it. */
export function amount(text: string, words: string, sign: string, more: Partial<Amount> = {}): Amount {
  return { ...at(text, words), sign, currency: sign, source: "sign", confidence: 1, ...more };
}
export const written = (text: string, words: string, currency: string, more: Partial<Amount> = {}): Amount => amount(text, words, currency, { source: "written", ...more });
export const open = (text: string, words: string, why?: Why, other?: string): Amount => amount(text, words, "USD", { currency: "", source: "undecided", confidence: 0, ...(why ? { why } : {}), ...(other ? { other } : {}) });
export const given = (text: string, words: string, currency: string, more: Partial<Amount> = {}): Amount => amount(text, words, "USD", { currency, source: "given", confidence: 0.9, ...more });
export const carried = (text: string, words: string, currency: string, more: Partial<Amount> = {}): Amount => amount(text, words, "USD", { currency, source: "document", confidence: 0.8, ...more });

export const names = (text: string, ...its: [words: string, country: string][]): Name[] => its.map(([words, country]) => ({ ...at(text, words), country }));

/** What a conversion says of itself. */
export const rates = (target: string, from: Rates["from"], date: string, more: Partial<Rates> = {}): Rates => ({ target, from, date, converted: 0, withoutRate: 0, leftOut: 0, withoutDate: 0, ...more });

/** A run on a text. */
export const run = (text: string, amounts: Amount[], more: Partial<MoneyDoc> = {}): MoneyDoc => ({ text, step: "document", amounts, names: [], countries: [], agency: false, home: "", ...more });

const spans = (pattern: RegExp): Span[] => [...ARTICLE.matchAll(pattern)].map((m) => ({ start: m.index, end: m.index + m[0].length }));
const NAMED: Name[] = spans(/Queensland|Australia(?:ns?)?\b/g).map((s) => ({ ...s, country: "AU" }));
const SIX_TIMES: Counted[] = [{ country: "AU", sure: 6, sentences: 4, doubtful: 0 }];

/** The article by its signs alone. */
export const bySign = (): MoneyDoc =>
  run(ARTICLE, spans(/A?\$[\d,]*\d/g).map((s, i) => ({ ...s, sign: i ? "USD" : "AUD", currency: i ? "USD" : "AUD", source: "sign", confidence: 1 })), { step: "sign" });

/** The article with what the rest of it says. */
export function byDocument(): MoneyDoc {
  const amounts = bySign().amounts.map((a, i): Amount => ({ ...a, currency: "AUD", source: i ? "document" : "written", confidence: i ? 0.8 : 1 }));
  return run(ARTICLE, amounts, { names: NAMED, countries: SIX_TIMES });
}

/** The article converted, as the lesson shows it. */
export function converted(target: string, rate: string, day: string, values: readonly string[], from: Rates["from"] = "document"): MoneyDoc {
  const doc = byDocument();
  const amounts = doc.amounts.map((a, i) => ({ ...a, converted: { value: values[i], rate, day } }));
  return { ...doc, step: "converted", told: true, amounts, rates: rates(target, from, day, { converted: 9 }), ...(from === "document" ? { dateAt: at(ARTICLE, "January 27, 2011") } : {}) };
}

export const inDollars = (): MoneyDoc => converted("USD", "0.9906825568797400", "2011-01-27", ["49534.13", "49534.13", "49534.13", "99068.26", "99068.26", "59440.95", "0.99", "99068.26", "4.95"]);
export const inWon = (): MoneyDoc => converted("KRW", "1101.747923438064", "2011-01-27", ["55087396", "55087396", "55087396", "110174792", "110174792", "66104875", "1102", "110174792", "5509"]);

const DAY = "2026-12-24";

/** The text about two countries. */
export const twoCountries = (): MoneyDoc =>
  run(TWO, [written(TWO, "C$142.10", "CAD", { converted: { value: "98.93", rate: "0.6961984116651478", day: DAY } }), open(TWO, "$3.20", "OTHER_COUNTRY", "US")], {
    step: "converted",
    names: names(TWO, ["Toronto", "CA"], ["Canadian", "CA"], ["New York", "US"]),
    countries: [{ country: "CA", sure: 2, sentences: 2, doubtful: 0 }, { country: "US", sure: 1, sentences: 1, doubtful: 1 }],
    rates: rates("USD", "publication", DAY, { converted: 1, leftOut: 1 }),
  });

const MINER = { converted: { value: "9.25", rate: "0.6516573239093346", day: DAY } };

/** The story of the news agency, and the same with a home country. */
export const agency = (): MoneyDoc =>
  run(AGENCY, [written(AGENCY, "A$14.20", "AUD", MINER), open(AGENCY, "$118", "AGENCY")], {
    step: "converted",
    names: names(AGENCY, ["PERTH", "AU"], ["Australia", "AU"]),
    countries: [{ country: "AU", sure: 2, sentences: 2, doubtful: 0 }],
    agency: true,
    agencyAt: at(AGENCY, "Reuters"),
    rates: rates("USD", "publication", DAY, { converted: 1, leftOut: 1 }),
  });
export const agencyFrom = (home: string): MoneyDoc =>
  run(AGENCY, [written(AGENCY, "A$14.20", "AUD", MINER), given(AGENCY, "$118", "USD", { converted: { value: "118.00", rate: "1", day: DAY } })], { step: "converted", home, rates: rates("USD", "publication", DAY, { converted: 2 }) });

/** The American text in US dollars, which one of its amounts is in already. */
export const texas = (): MoneyDoc =>
  run(TEXAS, [written(TEXAS, "US$3.10", "USD", { converted: { value: "3.10", rate: "1", day: DAY } }), open(TEXAS, "$4.50", "ONLY_US_DOLLARS")], {
    step: "converted",
    names: names(TEXAS, ["Texas", "US"], ["Dallas", "US"], ["Ohio", "US"]),
    countries: [{ country: "US", sure: 4, sentences: 2, doubtful: 0 }],
    rates: rates("USD", "publication", DAY, { converted: 1, leftOut: 1 }),
  });

/** The cafe, as it is, with its home country, and with its date too. */
export const cafe = (): MoneyDoc =>
  run(CAFE, [open(CAFE, "$5", "NONE_WRITTEN")], { step: "converted", names: names(CAFE, ["Adelaide", "AU"]), countries: [{ country: "AU", sure: 1, sentences: 1, doubtful: 0 }], rates: rates("USD", "none", "", { leftOut: 1 }) });
export const cafeAtHome = (): MoneyDoc => run(CAFE, [given(CAFE, "$5", "AUD")], { step: "converted", home: "AU", rates: rates("USD", "none", "", { withoutDate: 1 }) });
export const cafeDated = (): MoneyDoc => run(CAFE, [given(CAFE, "$5", "AUD", { converted: { value: "3.26", rate: "0.6516573239093346", day: DAY } })], { step: "converted", home: "AU", rates: rates("USD", "publication", DAY, { converted: 1 }) });
